# -*- coding: utf-8 -*-

# This code is customized by Bin Yang
#
# (C) Copyright 量子科技长三角产业创新中心 2026.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""
组装方式:

1. FilterMiddleRegion 放在原点, 始终水平、不旋转: 包含四个接点开路端口
   (open_l1/open_l2 左、open_r1/open_r2 右, 坐标 (±mid_length/2, 0),
   朝向与原设计一致)以及 n 个比特。bit_switch=True 时中线按 CoupledLineTee
   横向段拆分, 其余部分用 RouteStraight 经 connector 连接; bit_switch=False
   时保留整条 open_l2 -> open_r2 的 midline。
   接点端口属于中间区, 其坐标和方向恒为原设计, 不随半区旋转改变;
2. FilterHalfStageLeft / FilterHalfStageRight 两个原生布局的复合组件各放
   一个: 左侧默认 orientation '0', 右侧默认 orientation '0'。
   两者可分别通过 left_half_orientation / right_half_orientation 自定义;
   它们的 meander_l1 接到中间区的 open_l1 / open_r1 端口。
"""

import math

from qiskit_metal import Dict, designs, MetalGUI
from qiskit_metal.qlibrary.user_components.save_load import convert_keys_to_int, load_json
from qiskit_metal.qlibrary.user_components.reader import parameter_import

from qiskit_metal.qlibrary.user_components.composite_component.base import _fmt_um
from qiskit_metal.qlibrary.user_components.composite_component.filter_half_stage_left import (
    FilterHalfStageLeft)
from qiskit_metal.qlibrary.user_components.composite_component.filter_half_stage_right import (
    FilterHalfStageRight)
from qiskit_metal.qlibrary.user_components.composite_component.filter_middle_region_filpchip_singlebit import (
    FilterMiddleRegionV2_02_single_bit)


def _half_anchor_pos(side, ori, mid, origin_x=0.0, origin_y=0.0):
    """计算半区复合组件的 pos_x / pos_y(um), 使其与中线的接点锚定在
    (origin_x + side*mid/2, origin_y)。

    两个半区类都是原生布局(左侧接点在本地 (-mid/2, 0), 右侧接点在本地
    (+mid/2, 0)), 即接点本地位置 J = (side*mid/2, 0)。复合组件整体旋转 θ
    后接点落在 C + R(θ)·J; 令其等于目标点 (origin_x + side*mid/2, origin_y)
    反解出 C:
        C = (side*mid/2, 0) - R(θ)·(side*mid/2, 0)
          = (side*mid/2·(1-cosθ), -side*mid/2·sinθ)。
    再叠加 origin_x/origin_y 作为整体平移量。

    Args:
        side: 半区所在侧, -1.0 = 左侧, +1.0 = 右侧
        ori: 半区的 orientation(度)
        mid: mid_length(um)
        origin_x: 滤波器中心在 x 方向的全局偏移(um)
        origin_y: 滤波器中心在 y 方向的全局偏移(um)

    Returns:
        (pos_x, pos_y) 两个带单位的字符串
    """
    theta = math.radians(ori)
    m2 = mid / 2.0
    x = origin_x + side * m2 * (1.0 - math.cos(theta))
    y = origin_y - side * m2 * math.sin(theta)
    return _fmt_um(x), _fmt_um(y)


def _parse_length_um(design, value):
    """把长度参数统一转换为 um。

    generate_filter_V2_00 的数值参数沿用 um 约定；如果调用方传入带单位的
    字符串(例如 flip_chip 传的 '1.6mm')，则交给 QDesign 解析后换算为 um。
    无单位的纯数字字符串按 um 直接返回，避免被 QDesign 当作 mm 后再乘 1000。
    """
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            pass
        return design.parse_value(value) * 1000.0
    return float(value)


def _apply_filter_prefix(prefix, name):
    """把滤波器组件名前缀拼到单个复合组件名上。"""
    if not prefix:
        return name
    if name.startswith(f'{prefix}_'):
        return name
    separator = '' if str(prefix).endswith('_') else '_'
    return f'{prefix}{separator}{name}'

def generate_filter_V2_02_filpchip_singlebit(
        design=None,                       # 已创建的 QDesign; 不传时自动新建
        parameter_file_path=None,          # 可选参数文件路径, 最后导入到 design
        jj_dict=None,                      # 可选 Josephson junction 字典, 按 Q{i} 覆盖 cell 名
        pos_x=0.0,                         # 滤波器中心的全局 x 偏移(um)
        pos_y=-0.8,                         # 滤波器中心的全局 y 偏移(um)
        chip='C_chip', layer='11',
        chip2='Q_chip', layer2='21',
        cpw_width=8,                      # CPW 中心导体宽度(um)
        cpw_gap=5.8,                         # CPW 缝隙宽度(um)
        readout_width=4,                  # 读出传输线中心导体宽度(um)
        readout_gap=4,                    # 读出传输线缝隙宽度(um)
        readout_width2=8,           # 隧道桥平面处readout_width适配
        readout_gap2=5.8,             # 隧道桥处readout_gap适配
        coupler_width_c=25,
        coupler_gap_c=8,
        taper_length=150,                  # 电容/端口 taper 长度(um)
        filter_sep1=12000,                 # 左右两侧 cap1 中心之间的距离(um)
        filter_sep2=300,                  # cap1 与 cap2 之间 CPW 直线段长度(um)
        filter_sep3=300,                  # cap2 与 cap3 之间 CPW 直线段长度(um)
        capacitor_external_line_length_um=0,  # cap3 外部引出直线长度(um)；非 0 时由 half stage 内部生成
        mid_length=9000,                   # 中间比特区长度(um)
        total_length=16629.66,             # 左右侧 meander 与中间直通线的目标总长(um)
        fingle_length1=275.3715,           # 第一级交指电容指长(um)
        fingle_length2=177.9318,           # 第二级交指电容指长(um)
        fingle_length3=451.5194,           # 第三级交指电容指长(um)
        filter_total_length1=2391.74,      # 侧边滤波 stub l1 的总长度(um)
        filter_total_length2=2146.53,      # 侧边滤波 stub l2 的总长度(um)
        shift_y1=None,                     # RouteStraight 刻蚀区高出 finger 刻蚀区的距离(um); None 默认高出 20um
        shift_y2=None,                     # RouteStraight 刻蚀区低出 finger 刻蚀区的距离(um); None 默认低出 20um
        bit_switch=True,                   # True 时生成中间区比特单元
        n_units=7,                          # 中间区比特单元数量
        midline_connector_length=10.0,      # 中间区中线 connector 长度(um)
        midline_connector_x_list=None,      # 非 None 时启用分段中线特殊模式(um)
        midline_meander_length=None,        # 分段中线 RouteMeander 总长度; None 自动
        midline_meander_spacing='0.1mm',    # 分段中线 RouteMeander 间距
        midline_meander_asymmetry='0mm',    # 分段中线 RouteMeander 不对称量
        midline_meander_start_straight='0.1mm',  # 分段中线 RouteMeander 起始直线
        midline_meander_trace_width=None,   # 分段中线 RouteMeander 线宽; None 使用 readout_width2
        midline_meander_trace_gap=None,     # 分段中线 RouteMeander 线缝; None 使用 readout_gap2
        midline_meander_fillet=None,        # 分段中线 RouteMeander fillet; None 自动
        total_length_list=[4370.2, 4268.831, 4075.961, 4108.49,
                           4184.79, 4248.564, 4203.904],   # 各 Q-TQ 连接线总长(um)
        coupling_length_list=[333.258, 353.547, 470.205, 366.331,
                              477.519, 338.776, 305.981],   # 各 TQ 耦合长度(um)
        pad_switch=True,                   # True 时生成 pad 与 cpw_l3
        chip_size_x='24mm',                # 自动新建 chip 时的 x 尺寸
        chip_size_y='24mm',                # 自动新建 chip 时的 y 尺寸
        pad_pos_x=11000 - 2100 - (-800),                 # pad tie 到滤波器中心的距离(um)
        left_half_name='left_half',        # 左半区复合组件名
        right_half_name='right_half',      # 右半区复合组件名
        middle_region_name='middle_region',# 中间区复合组件名
        left_half_orientation='0',         # 左半区整体旋转角(度)
        right_half_orientation='0',        # 右半区整体旋转角(度)
        meander_l1_length=None,            # 主 meander 长度; None 时按 (total-mid)/2 自动计算(um)
        meander_l1_spacing='0.2mm',        # 主 meander 蛇形线间距
        meander_l1_asymmetry='0mm',        # 主 meander 首末蛇形线长度差
        meander_l1_start_straight='0.1mm', # 主 meander 起点直线段长度
        meander_l1_straight_length='0.02mm',  # meander_l1_length=0 且垂直姿态时, L 形直连的 lead 长度
        meander_l1_straight_fillet='0.005mm',# meander_l1_length=0 且垂直姿态时, L 形直连的 fillet
        filter_prefix='purcell_filter',#滤波器组件前缀
        end_to_middle_y_um=-800,#仅分段中线模式:左右半区整体上下平移的距离um
        d_In=8,#倒装焊间距
):
    """生成完整滤波器版图。

    两个半区的侧边滤波 stub(filter_meander_l1/l2)已改为 RouteStraight
    L 形直连, 因此该部分不再与 filter_V2_00 的 RouteMeander 完全一致;
    其余主线、电容、中间比特区等布局仍与原 filter_V2_00 一致。

    design 不传时自动新建 DesignPlanar 并配置 chip(尺寸取 chip_size_x /
    chip_size_y); 传入已有 design 时直接复用: 不覆盖其 chip 配置和
    variables、不清空已有组件, 只替换掉上一次生成的三个复合组件
    (左/右半区 + 中间区)及其子组件, 因此对同一 design 可重复调用。

    pad_switch=False 时左右半区不生成 pad 端口(及 pad→cap3 的引出直线
    cpw_l3), 链路末端停在 cap3。

    meander_l1_length=0 时进入零长度直连模式: cap1 会移动到 open_l1/open_r1
    附近; 半区为垂直姿态时再错开一个 lead 长度, 并生成一条 L 形
    RouteStraight 连接(长度/fillet 由 meander_l1_straight_length /
    meander_l1_straight_fillet 控制)。

    Args:
        design: 可选, 已创建的 QDesign 对象, 不传时自动新建
        pos_x: 滤波器中心在 x 方向的全局偏移(um), 默认 0
        pos_y: 滤波器中心在 y 方向的全局偏移(um), 默认 0
        end_to_middle_y_um: 仅在启用分段中线模式(midline_connector_x_list
            非 None)时, 将左右两个半区整体沿 y 方向平移的距离(um)
        chip: 三个复合组件及其子组件使用的 chip, 默认 'main'
        filter_prefix: 三个复合组件及其普通子组件名称的统一前缀(外部布线
            readout_connector_left/right 使用不带该前缀的半区原始名)
        meander_l1_straight_length: 零长度直连模式下垂直姿态 RouteStraight
            的 lead 直线长度(默认 0.02mm)
        meander_l1_straight_fillet: 零长度直连模式下垂直姿态 RouteStraight
            的 fillet(默认 0.005mm)
        shift_y1: 左/右半区上方 stub 的 RouteStraight 刻蚀区高出 finger
            刻蚀区半高的距离(um); None 时默认 20um
        shift_y2: 左/右半区下方 stub 的 RouteStraight 刻蚀区低出 finger
            刻蚀区半高的距离(um); None 时默认 20um

    Returns:
        design: 已创建并完成滤波器组件构建的 QDesign 对象。
    """
    if design is None:
        design = designs.DesignFlipChip()
        gui = MetalGUI(design)
        # design.chips.main.size['size_x'] = chip_size_x
        # design.chips.main.size['size_y'] = chip_size_y
        design.chips['C_chip']['material'] = 'sapphire'
        design.chips['C_chip']['size']['size_z'] = '-430um'
        design.chips['Q_chip']['material'] = 'sapphire'
        design.chips['Q_chip']['size']['center_z'] = f'{d_In}um'
        design.chips['Q_chip']['size']['size_z'] = '430um'
        design.variables['sample_holder_top'] = f'{430 + d_In}um'
        design.variables['sample_holder_bottom'] = '430um'
        design.variables.cpw_width = f'{cpw_width}um'
        design.variables.cpw_gap = f'{cpw_gap}um'
        design.overwrite_enabled = True

    total_length_um = _parse_length_um(design, total_length)
    # 如果要打开比特，total_length的值要减去connector的总长度
    if bit_switch:
        total_length_um = total_length_um - 2*n_units * midline_connector_length

    # 三个滤波器复合组件及其普通子组件统一使用 filter_prefix 前缀。
    # 三个子类内部通过 _CompositeBase.sub_name() 生成子组件名, 即
    # ``父组件名_子组件key``, 因此这里只需改写三个父组件名, 子组件名会自动带前缀;
    # readout_connector_left/right 由半区类使用不带 filter_prefix 的半区原始名
    # (例如 left_half_2_readout_connector_left), 以兼容外部布线查找逻辑。
    raw_left_half_name = left_half_name
    raw_right_half_name = right_half_name
    raw_component_names = (raw_left_half_name, raw_right_half_name, middle_region_name,
                           'readout_connector_left', 'readout_connector_right')
    left_half_name = _apply_filter_prefix(filter_prefix, left_half_name)
    right_half_name = _apply_filter_prefix(filter_prefix, right_half_name)
    middle_region_name = _apply_filter_prefix(filter_prefix, middle_region_name)

    # 清掉上一次生成的三个复合组件及其子组件(同名组件无法重复创建):
    # 传入已有 design 时不删其他组件, 因此对同一 design 可重复调用
    # 同时清理带前缀和不带前缀的历史名称, 避免切换 filter_prefix 后残留旧组件。
    for prefix in set(raw_component_names + (left_half_name, right_half_name,
                                            middle_region_name)):
        for name in [n for n in design.components
                     if n == prefix or n.startswith(f'{prefix}_')]:
            design.delete_component(name)
    # 三个复合组件共用的传输线参数
    common = dict(cpw_width=f'{cpw_width}um', cpw_gap=f'{cpw_gap}um',
                   readout_width=f'{readout_width}um', readout_gap=f'{readout_gap}um',
                   taper_length=f'{taper_length}um',
                   filter_sep1=f'{filter_sep1}um', filter_sep2=f'{filter_sep2}um',
                   filter_sep3=f'{filter_sep3}um',
                   fingle_length1=f'{fingle_length1}um',
                   fingle_length2=f'{fingle_length2}um',
                   fingle_length3=f'{fingle_length3}um',
                   chip=chip, layer=layer,chip2=chip2,layer2=layer2)

    # 1. 中间比特区 —— 平放在原点、不旋转。它包含四个接点开路端口
    #    (open_l1/open_l2 左、open_r1/open_r2 右, 坐标 (±mid_length/2, 0),
    #    朝向与原设计一致), 因此无论两个半区取什么角度, 接点的坐标和
    #    方向都保持原设计、不随旋转改变(必须先于两个半区创建, 半区的
    #    meander_l1 要接它的 open_l1/open_r1 pin)。
    #    bit_switch=True 时中线按 CoupledLineTee 横向段拆分, 其余部分用
    #    RouteStraight + connector 连接; bit_switch=False 时只保留整条中线、
    #    不放比特, 与原 filter_V2_00 一致。
    middle_n_units = n_units
    if midline_connector_x_list is None and not bit_switch:
        middle_n_units = 0

    FilterMiddleRegionV2_02_single_bit(design, middle_region_name,
                       options=Dict(
                                       pos_x=_fmt_um(pos_x),
                                       pos_y=_fmt_um(pos_y),
                                       mid_length=f'{mid_length}um',
                                       total_length=_fmt_um(total_length_um),
                                       n_units=middle_n_units,
                                       midline_connector_length=f'{midline_connector_length}um',
                                       midline_connector_x_list=midline_connector_x_list,
                                       end_to_middle_y_um=end_to_middle_y_um,
                                       midline_meander_length=midline_meander_length,
                                       midline_meander_spacing=midline_meander_spacing,
                                       midline_meander_asymmetry=midline_meander_asymmetry,
                                       midline_meander_start_straight=midline_meander_start_straight,
                                       midline_meander_trace_width=midline_meander_trace_width,
                                       midline_meander_trace_gap=midline_meander_trace_gap,
                                       midline_meander_fillet=midline_meander_fillet,
                                       total_length_list=total_length_list,
                                       coupling_length_list=coupling_length_list,
                                       readout_width2=f'{readout_width2}um',
                                       readout_gap2=f'{readout_gap2}um',
                                       coupler_width_c = f'{coupler_width_c}um',
                                       coupler_gap_c= f'{coupler_gap_c}um',
                                       **common))

    # 2. 左/右两个半区 —— 分别用原生左布局/原生右布局的两个复合组件
    #    平移/旋转放置(右半区默认 orientation='0' 即正确摆放在右侧)。
    #    接点锚定: 无论取什么角度, 半区本地接点(±mid_length/2, 0)都落在
    #    全局 (±mid_length/2, 0)(C = target − R(J) 反推), 使 meander_l1
    #    恰好接到中间区固定不动的接点端口。
    half_opts = Dict(middle_region_name=middle_region_name,
                     pad_switch=pad_switch,
                     mid_length=f'{mid_length}um',
                     total_length=_fmt_um(total_length_um),
                     filter_total_length1=f'{filter_total_length1}um',
                     filter_total_length2=f'{filter_total_length2}um',
                     shift_y1=(_fmt_um(shift_y1)
                               if shift_y1 is not None else None),
                     shift_y2=(_fmt_um(shift_y2)
                               if shift_y2 is not None else None),
                     capacitor_external_line_length_um=_fmt_um(
                         capacitor_external_line_length_um),
                     pad_pos_x=f'{pad_pos_x}um',
                     meander_l1_length=meander_l1_length,
                     meander_l1_spacing=meander_l1_spacing,
                     meander_l1_asymmetry=meander_l1_asymmetry,
                     meander_l1_start_straight=meander_l1_start_straight,
                     meander_l1_straight_length=meander_l1_straight_length,
                     meander_l1_straight_fillet=meander_l1_straight_fillet,
                     **common)
    half_origin_y = pos_y
    if midline_connector_x_list is not None:
        half_origin_y = pos_y + _parse_length_um(design, end_to_middle_y_um)
    lx, ly = _half_anchor_pos(-1.0, float(left_half_orientation), mid_length,
                              pos_x, half_origin_y)
    rx, ry = _half_anchor_pos(1.0, float(right_half_orientation), mid_length,
                              pos_x, half_origin_y)
    FilterHalfStageLeft(design, left_half_name,
                        options=Dict(pos_x=lx, pos_y=ly,
                                     orientation=left_half_orientation,
                                     routing_connector_base_name=raw_left_half_name,
                                     **half_opts))
    FilterHalfStageRight(design, right_half_name,
                         options=Dict(pos_x=rx, pos_y=ry,
                                      orientation=right_half_orientation,
                                      routing_connector_base_name=raw_right_half_name,
                                      **half_opts))
    if jj_dict is not None and midline_connector_x_list is None:
        for i in range(n_units):
            design.components[f'{middle_region_name}_Q{i + 1}'].options.gds_cell_name = \
                jj_dict[f'Q{i + 1}']

    if parameter_file_path is not None:
        parameter_import(design, convert_keys_to_int(load_json(parameter_file_path)))
    return design, gui