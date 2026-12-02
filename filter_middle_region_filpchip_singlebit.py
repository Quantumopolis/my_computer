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
滤波器中间比特区复合组件 FilterMiddleRegion。
"""

from collections import OrderedDict  # 导入有序字典, 用于构造 jogged extension

from qiskit_metal import Dict  # Qiskit Metal 可嵌套选项字典
from qiskit_metal.qlibrary.terminations.open_to_ground import OpenToGround  # 开路接地端口组件
from qiskit_metal.qlibrary.tlines.straight_path import RouteStraight  # 直线传输线组件
from qiskit_metal.qlibrary.tlines.meandered import RouteMeander  # 蛇形传输线组件
from qiskit_metal.qlibrary.couplers.coupled_line_tee import CoupledLineTee  # 耦合线 T 型结组件
from qiskit_metal.qlibrary.user_components.my_qcomponent import MyConnector, MyTR  # 比特环与自定义连接器
# from qiskit_metal.qlibrary.user_components.my_qcomponent import Transmon_Ring_single_bit, Transmon_Ring_double_bit  # 单比特环组件
from qiskit_metal.qlibrary.user_components.my_qcomponent_add import Transmon_Ring_single_bit_V02, CoupledLineTeePrime, CoupledLineTeeSecond  # 单比特环组件

from qiskit_metal.qlibrary.user_components.composite_component.base import (  # 导入复合组件基类和格式化工具
    _CompositeBase, _fmt_um)  # 基类负责整体平移旋转, _fmt_um 把 um 数值转字符串


def _parse_um(value):  # 把长度字符串解析为 um 数值
    """Parse a connector coordinate to micrometers."""
    if isinstance(value, str):  # 仅字符串需要识别单位
        value = value.strip()  # 去掉首尾空白
        if value.endswith('mm'):  # 毫米转微米
            return float(value[:-2]) * 1000.0
        if value.endswith('um'):  # 微米直接使用
            return float(value[:-2])
        if value.endswith('nm'):  # 纳米转微米
            return float(value[:-2]) / 1000.0
    return float(value)  # 非字符串或纯数字直接转浮点数

class FilterMiddleRegionV2_02_single_bit(_CompositeBase):  # 滤波器中间比特区复合组件, 继承复合组件基类
    """中间比特区(复合组件)。

    本地布局(x 沿主传输线, 原点 = 整个滤波器的中心, 保持水平不旋转):

    * open_l1/open_l2(左)与 open_r1/open_r2(右): 四个接点开路端口,
      坐标固定为 (±mid_length/2, 0), 朝向与原设计 filter_V2_00 一致
      (open_l1 '0' / open_l2 '180' / open_r1 '180' / open_r2 '0')。
      它们属于本组件 —— 中间比特区始终水平、不旋转, 因此无论左右半区
      旋转到什么角度, 接点的坐标和方向都保持原设计、不随旋转改变。
    * midline: n_units == 0 时连接 open_l2 -> open_r2 的直线。n_units > 0 时
      拆分为多段: open_l2 -> connector -> CoupledLineTee 横向段 -> connector
      -> ... -> open_r2。相邻 CoupledLineTee 横向段之间的 RouteStraight 通过
      MyConnector 连接, 因此整个中线长度 = RouteStraight 长度 + connector
      长度 + CoupledLineTee 横向段长度。
    * midline_connector_x_list 非 None 时启用分段中线特殊模式: 左右两端仍用
      四个 OpenToGround 端口(open_l1/open_l2 在左, open_r1/open_r2 在右)。
    * n 个单元沿 x 方向等间距(unit_spacing)居中排列, 与 filter_V2_00 一致:
      奇数编号(1,3,5,7)比特在上方(y=-bit_offset), Tee 朝上(orientation '0'),
      偶数编号(2,4,6)比特在下方(y=+bit_offset), Tee 朝下(orientation '180')。
    * 每个单元: Q{i} = Transmon_Ring(只启用朝向 Tee 一侧的 T 形,
      奇数 include_T1、偶数 include_T3; 由于 Transmon_Ring 按启用的 T 形
      顺序命名 pin, 连接 pin 恒为 'T_pin_1'),
      TQ{i} = CoupledLineTee(prime 线即中线上的主传输线),
      meander_Q{i} = TQ{i}.second_end → Q{i}.T_pin_1 的蛇形线,
      长度由 total_length_list[i] 给定, 耦合长度由 coupling_length_list[i] 给定。
    """

    default_options = Dict(  # 定义复合组件默认选项
        pos_x='0um', pos_y='0um', orientation='0',
        chip='C_chip', layer='11',
        chip2='Q_chip', layer2='21',
        mid_length='9000um',  # 中间区横向长度
        readout_width='8um', readout_gap='6.3um',  # 主线端口线宽和线缝
        readout_width2='8um', readout_gap2='6.3um',  # connector/prime 线宽和线缝
        cpw_width='8um', cpw_gap='6.3um',  # 比特连接线 CPW 线宽和线缝
        n_units=7, unit_spacing='1200um', bit_offset='1.6mm',  # 比特数量、横向间距、上下偏移
        midline_connector_length='10um',  # 中线连接器长度
        # 分段中线特殊模式。midline_connector_x_list 非 None 时启用:
        # n_units 表示 qubit 数, 每个 qubit 左右边界各一个 connector。
        midline_connector_x_list=None,  # 非 None 时启用分段中线特殊模式
        end_to_middle_y_um=-0.8,  # 分段中线模式下四个 open 端口的纵向偏移(um)
        # 分段中线里的 RouteMeander 参数。length 单位使用与其它长度选项一致的字符串。
        midline_meander_length=None,  # 每段中线蛇形线总长度, None 自动
        total_length=None,  # 分段中线的总目标长度；用于按 connector_xs 反推每段蛇形线长度
        midline_meander_spacing='0.1mm',  # 中线蛇形线相邻折返间距
        midline_meander_asymmetry='0um',  # 中线蛇形线不对称量
        midline_meander_start_straight='0.1mm',  # 中线蛇形线起始直线长度
        midline_meander_trace_width=None,  # 中线蛇形线线宽, None 用 readout_width2
        midline_meander_trace_gap=None,  # 中线蛇形线线缝, None 用 readout_gap2
        midline_meander_fillet=None,  # 中线蛇形线圆角半径, None 自动计算
        # 每条 Q-TQ 连接线的总长度与耦合长度(与 filter_V2_00 默认一致)
        total_length_list=[4370.2, 4268.831, 4075.961, 4108.49,
                           4184.79, 4248.564, 4203.904],  # 每个 Q-TQ 连接蛇形线总长度
        coupling_length_list=[333.258, 353.547, 470.205, 366.331,
                              477.519, 338.776, 305.981],  # 每个 TQ 耦合长度
        # ---- Transmon_Ring 几何参数 ----
        outer_radius='330um', inner_radius='230um',
        rect_width='700um', rect_height='140um',
        rect_rotation='0',
        fillet_radius='30um',
        # JJ 蚀刻图形参数
        JJ_etch_width='10um',
        JJ_etch_height='200um',
        JJ_etch_center_hole='10um',
        JJ_etch_up1_w='4um',
        JJ_etch_up1_h='2um',
        JJ_etch_up2_w='7um',
        JJ_etch_up2_h='2um',
        # 四个 T 形独立开关
        include_T1='False',  # 0° 方向（上）
        include_T2='True',  # 90° 方向（右）
        include_T3='False',  # 180° 方向（下）
        include_T4='True',  # 270° 方向（左）
        # T形结构参数
        stack_rect_bottom_w='50um',
        stack_rect_bottom_h='10um',
        stack_rect_top_w='25um',
        stack_rect_top_h='200um',
        stack_rect_x_offset='0um',
        T_y_offset='-24.5um',
        T_gap='8um',
        fillet_radius_T='10um',
        T_pin_width='10um',
        # 谐振腔耦合 T 形（Tqr，独立参数组）
        include_Tqr='True',  # 开关
        Tqr_angle='-45',  # 角度（度），相对基础坐标系
        Tqr_y_offset='-24.5um',
        Tqr_stack_rect_bottom_w='50um',
        Tqr_stack_rect_bottom_h='10um',
        Tqr_stack_rect_top_w='8um',
        Tqr_stack_rect_top_h='200um',
        Tqr_stack_rect_x_offset='0um',
        Tqr_T_gap='6.3um',
        Tqr_fillet_radius_T='10um',
        Tqr_pin_width='10um',
        # ---- CoupledLineTee 参数 ----
        coupling_space='-19.6um',  # CoupledLineTee 耦合间距 3um
    )
    TOOLTIP = "中间比特区: 四个接点端口 + midline 中线 + n 个 Transmon_Ring + CoupledLineTee + meander 连接线"  # GUI 提示文本

    def _midline_connector_x_list_um(self):  # 将中线连接器 x 坐标列表解析为 um
        """Return parsed connector x-coordinates in um, or None if not enabled."""
        raw = self.p.midline_connector_x_list  # 取分段中线连接器原始坐标
        if raw is None:  # 未启用分段中线模式
            return None
        return [_parse_um(v) for v in raw]  # 逐个转换为 um 并返回

    def _midline_meander_fillet_um(self):  # 计算中线蛇形线的圆角半径(um)
        """Return the midline meander fillet in um."""
        if self.p.midline_meander_fillet is None:  # 未显式指定时按间距自动推导
            spacing_mm = float(self.p.midline_meander_spacing)  # 解析蛇形线间距
            return spacing_mm * 500.0 - 1.0  # 自动圆角约等于半个间距并留 1um 余量
        return float(self.p.midline_meander_fillet) * 1000.0  # 显式圆角值转 um

    def _make(self, mid, rw, rg, rw2, rg2, connector_xs,
              connector_len_um, end_y_um, straight_opts2):
        """在临时 pin 组件上实际创建左右两端 RouteStraight, 返回实际长度和(um)。

        open 端口带纵向偏移后, 两端路径不能再用 x 坐标差值估算; 这里通过
        make 真实生成临时 open/connector/RouteStraight, 读取 QRoute.length,
        再删除临时组件。
        """
        prefix = f'__filter_middle_endpoint_calc_{id(self)}__'
        names = []
        try:
            left_open = OpenToGround(
                self.design, prefix + 'left_open',
                options=Dict(chip=self.p.chip2, layer=self.p.layer2,
                             pos_x=_fmt_um(-mid / 2.0), pos_y=_fmt_um(end_y_um),
                             orientation='180', width=_fmt_um(rw),
                             gap=_fmt_um(rg),))
            names.append(left_open.name)

            right_open = OpenToGround(
                self.design, prefix + 'right_open',
                options=Dict(chip=self.p.chip2, layer=self.p.layer2,
                             pos_x=_fmt_um(mid / 2.0), pos_y=_fmt_um(end_y_um),
                             orientation='0', width=_fmt_um(rw),
                             gap=_fmt_um(rg),))
            names.append(right_open.name)

            c0 = MyConnector(
                self.design, prefix + 'c0',
                options=Dict(chip=self.p.chip2, layer=self.p.layer2,
                             pos_x=_fmt_um(connector_xs[0]), pos_y='0um',
                             orientation='0', length=_fmt_um(connector_len_um),
                             width=_fmt_um(rw2), gap=_fmt_um(rg2),
                             width0=_fmt_um(rw), gap0=_fmt_um(rg),))
            names.append(c0.name)

            c_last = MyConnector(
                self.design, prefix + 'c_last',
                options=Dict(chip=self.p.chip2, layer=self.p.layer2,
                             pos_x=_fmt_um(connector_xs[-1]), pos_y='0um',
                             orientation='0', length=_fmt_um(connector_len_um),
                             width=_fmt_um(rw), gap=_fmt_um(rg),
                             width0=_fmt_um(rw2), gap0=_fmt_um(rg2),))
            names.append(c_last.name)

            left_route = RouteStraight(
                self.design, prefix + 'left_route',
                options=Dict(pin_inputs=Dict(
                    start_pin=Dict(component=left_open.name, pin='open'),
                    end_pin=Dict(component=c0.name, pin='c_pin_l')),
                    **straight_opts2))
            names.append(left_route.name)

            right_route = RouteStraight(
                self.design, prefix + 'right_route',
                options=Dict(pin_inputs=Dict(
                    start_pin=Dict(component=c_last.name, pin='c_pin_r'),
                    end_pin=Dict(component=right_open.name, pin='open')),
                    **straight_opts2))
            names.append(right_route.name)

            return (left_route.length + right_route.length) * 1000.0
        finally:
            for name in reversed(names):
                try:
                    self.design.delete_component(name)
                except Exception:
                    pass

    def _iter_midline_split_specs(self, n, mid, rw, rg, rw2, rg2,  # 构造分段中线特殊模式的子组件规格
                                  connector_xs):  # connector_xs 为已解析的连接器 x 坐标
        """Build the alternating straight/meander midline special case.

        The number of MyConnector instances is ``2 * n``.  The first and last
        endpoint leads, plus each qubit-spanning connector pair, are drawn as
        RouteStraight; the gap sections between qubits are drawn as RouteMeander:

        open_l2(open) -> straight -> c0 -> straight -> c1 -> meander ->
        c2 -> straight -> c3 -> meander -> ... -> c_last -> straight ->
        open_r2(open)
        """
        p = self.p  # 取当前解析后的选项
        connector_len_um = float(p.midline_connector_length) * 1000.0  # 连接器长度转 um
        connector_opts = dict(width=_fmt_um(rw), gap=_fmt_um(rg),  # 连接器宽缝使用适配线宽
                              width0=_fmt_um(rw2), gap0=_fmt_um(rg2),  # 连接器另一端宽缝使用主线参数
                              length=_fmt_um(connector_len_um),  # 设置连接器长度
                              chip=self.p.chip2, layer=self.p.layer2,)  # 连接器所在层
        connector_opts2 = dict(width=_fmt_um(rw2), gap=_fmt_um(rg2),  # 第二种连接器: 左宽右窄
                               width0=_fmt_um(rw), gap0=_fmt_um(rg),  # 左端使用适配宽缝
                               length=_fmt_um(connector_len_um),  # 设置连接器长度
                               chip=self.p.chip2, layer=self.p.layer2,)  # 连接器所在层
        straight_opts = dict(hfss_wire_bonds=False,  # 直线段关闭 HFSS wire bond
                             chip=self.p.chip2, layer=self.p.layer2, # 直线段所在层
                             trace_width=_fmt_um(rw2),  # 直线段中心导体宽度
                             trace_gap=_fmt_um(rg2))  # 直线段缝隙宽度
        straight_opts2 = dict(hfss_wire_bonds=False,  # 直线段关闭 HFSS wire bond
                             layer=p.layer,  # 直线段所在层
                             trace_width=_fmt_um(rw),  # 直线段中心导体宽度
                             trace_gap=_fmt_um(rg))  # 直线段缝隙宽度
        #真实计算,后面会删掉
        straight_opts3_true = dict(hfss_wire_bonds=False,  # 直线段关闭 HFSS wire bond
                              layer=p.layer,  # 直线段所在层
                              trace_width=_fmt_um(rw),  # 直线段中心导体宽度
                              trace_gap=_fmt_um(rg),  # 直线段缝隙宽度
                              fillet=_fmt_um(50),  # 直线段圆角半径
                              lead=Dict(start_straight='50um',
                                        end_straight='50um'))  # 直线段两端 lead
        requested_meander_len_um = None  # 默认不显式指定每段蛇形线长度
        if p.midline_meander_length is not None:  # 用户显式传入长度
            requested_meander_len_um = float(p.midline_meander_length) * 1000.0  # 转为 um
        elif p.total_length is not None:  # 根据总目标长度和连接器 x 坐标自动反推
            # 左右中线端点现在使用 OpenToGround, open pin 位于 ±mid/2。
            cap1_right_connector_x = -mid / 2.0
            cap1_left_connector_x = mid / 2.0
            end_y_um = _parse_um(p.end_to_middle_y_um)
            connector_xs_length = 0.0
            if end_y_um == 0.0:
                # 纵坐标不偏移时保持原计算: 两端只按 x 方向长度估算。
                connector_xs_length = connector_xs[0] - cap1_right_connector_x - connector_len_um / 2.0  #左端 lead -> c0
                #每个 qubit 的 c[2i] -> c[2i+1]
                for idx in range(0, len(connector_xs), 2):
                    connector_xs_length += connector_xs[idx + 1] - connector_xs[idx] - connector_len_um
                connector_xs_length += cap1_left_connector_x - connector_xs[-1] - connector_len_um / 2.0 #c_last -> 右端 lead
            else:
                # open 端口纵向偏移后, 通过 _make 实际创建两端 RouteStraight,
                # 读取其真实长度, 而不是用 x 坐标差值估算。
                connector_xs_length = self._make(
                    mid, rw, rg, rw2, rg2, connector_xs,
                    connector_len_um, end_y_um, straight_opts3_true)
                #每个 qubit 的 c[2i] -> c[2i+1]
                for idx in range(0, len(connector_xs), 2):
                    connector_xs_length += connector_xs[idx + 1] - connector_xs[idx] - connector_len_um
            total_length_um = float(p.total_length) * 1000.0  # 总目标长度转 um
            requested_meander_len_um = (  # 剩余长度平均分给每段 RouteMeander
                (total_length_um - connector_xs_length - connector_len_um * 2 * n) / (n - 1))
        meander_fillet_um = self._midline_meander_fillet_um()  # 获取中线蛇形线圆角半径
        meander_trace_width_um = (  # 中线蛇形线线宽, 未指定时使用 rw2
            float(p.midline_meander_trace_width) * 1000.0  # 解析显式指定线宽
            if p.midline_meander_trace_width is not None else rw)  # 未指定时回退到 rw2
        meander_trace_gap_um = (  # 中线蛇形线线缝, 未指定时使用 rg2
            float(p.midline_meander_trace_gap) * 1000.0  # 解析显式指定线缝
            if p.midline_meander_trace_gap is not None else rg)  # 未指定时回退到 rg2
        meander_opts = dict(fillet=_fmt_um(meander_fillet_um), layer=p.layer)  # 设置中线蛇形线圆角

        for left_x, right_x in zip(connector_xs, connector_xs[1:]):  # 逐对检查相邻连接器
            if right_x - left_x <= connector_len_um:  # 间距必须大于连接器长度
                raise ValueError(  # 间距不足则报错
                    'Adjacent midline connector x-coordinates must be '
                    'separated by more than midline_connector_length.')

        specs = []  # 初始化子组件规格列表
        connector_names = []  # 初始化连接器名字列表
        for idx, x_um in enumerate(connector_xs):  # 逐个创建中线连接器
            key = f'midline_conn_{idx + 1}'  # 生成连接器子组件名
            connector_names.append(key)  # 记录连接器名
            current_opts = connector_opts2 if idx % 2 == 0 else connector_opts  # 奇偶连接器交替使用两种选项
            orientation = 0.0  # 统一水平放置, 由选项交换宽窄端
            specs.append((key, MyConnector,  # 将连接器加入子组件规格
                          dict(_x=x_um, _y=0.0, _o=orientation,  # 水平放置在指定 x 坐标
                               **current_opts)))  # 合并当前连接器对应的选项
        # 创建从左中线端点 open_l2.open 到第一个的直线
        specs.append(('midline_seg_0', RouteStraight,
                      dict(pin_inputs=Dict(  # 定义起止 pin
                               start_pin=Dict(component=self.sub_name('open_l2'),  # 起点为左侧中线端口
                                              pin='open'),
                               end_pin=Dict(component=self.sub_name(connector_names[0]),  # 终点为第一个连接器
                                            pin='c_pin_l')),
                           **straight_opts3_true)))  # 合并直线段公共选项
        #创建中间比特的RouteStraight以及RouteMeander连线
        for j in range(n):
            # 每个 qubit 左右边界之间先走直线
            qubit_left_conn = connector_names[2 * j]  # 当前 qubit 左边界 connector
            qubit_right_conn = connector_names[2 * j + 1]  # 当前 qubit 右边界 connector
            specs.append((f'midline_seg_{j + 1}', RouteStraight,  # 创建当前 qubit 横向直线
            dict(pin_inputs=Dict(  # 定义起止 pin
                    start_pin=Dict(component=self.sub_name(qubit_left_conn),  # 起点为左边界 connector
                                    pin='c_pin_r'),
                    end_pin=Dict(component=self.sub_name(qubit_right_conn),  # 终点为右边界 connector
                                    pin='c_pin_l')),
                **straight_opts)))  # 合并直线段公共选项

            # qubit 之间的 gap 用 RouteMeander
            if j < n - 1:
                gap_left_conn = qubit_right_conn  # gap 左端为当前 qubit 右边界
                gap_right_conn = connector_names[2 * j + 2]  # gap 右端为下一个 qubit 左边界
                left_x = connector_xs[2 * j + 1]  # gap 左 connector 中心 x
                right_x = connector_xs[2 * j + 2]  # gap 右 connector 中心 x
                direct_um = right_x - left_x - connector_len_um  # gap 两 pin 之间的直线可用距离

                # 使用反推出的蛇形线长度
                meander_len_um = requested_meander_len_um
                if meander_len_um < direct_um + 2.0 * meander_fillet_um:  # 长度不足以容纳圆角
                    raise ValueError(  # 报错提示长度过短
                        'midline_meander_length is too short for the '
                        'connector spacing.')

                specs.append((f'midline_meander_{j + 1}', RouteMeander,  # 创建当前 gap 蛇形线
                              dict(total_length=_fmt_um(meander_len_um),  # 设置蛇形线总长度
                                   trace_width=_fmt_um(meander_trace_width_um),  # 设置中心导体宽度
                                   trace_gap=_fmt_um(meander_trace_gap_um),  # 设置缝隙宽度
                                   hfss_wire_bonds=False,  # 关闭 HFSS wire bond
                                   pin_inputs=Dict(  # 定义蛇形线起止 pin
                                       start_pin=Dict(component=self.sub_name(gap_left_conn),  # 起点为 gap 左 connector
                                                      pin='c_pin_r'),
                                       end_pin=Dict(component=self.sub_name(gap_right_conn),  # 终点为 gap 右 connector
                                                    pin='c_pin_l')),
                                   lead=Dict(  # 设置蛇形线起点引线
                                       start_straight=float(p.midline_meander_start_straight),  # 起点直线长度
                                       start_jogged_extension=OrderedDict()),  # 空 jog 扩展
                                   meander=Dict(  # 设置蛇形参数
                                       spacing=float(p.midline_meander_spacing),  # 蛇形折返间距
                                       asymmetry=float(p.midline_meander_asymmetry)),  # 蛇形不对称量
                                   **meander_opts)))  # 合并蛇形线圆角选项
        # 创建最后一个 connector 到右中线端点 open_r2.open 的直线
        specs.append((f'midline_seg_{n + 1}', RouteStraight,
                      dict(pin_inputs=Dict(  # 定义起止 pin
                               start_pin=Dict(component=self.sub_name(connector_names[-1]),  # 起点为最后一个 connector
                                              pin='c_pin_r'),
                               end_pin=Dict(component=self.sub_name('open_r2'),  # 终点为右侧中线端口
                                            pin='open')),
                           **straight_opts3_true)))
        return specs

    def _iter_sub_specs(self):  # 构造 FilterMiddleRegion 所有子组件规格
        p = self.p  # 当前解析后的选项对象
        n = int(p.n_units)  # 中间区比特单元数量
        spacing_um = float(p.unit_spacing) * 1000.0  # 相邻单元横向间距转 um
        start_x = -(n - 1) * spacing_um / 2.0  # 使 n 个单元沿 x 居中的起始坐标
        bit_offset_um = float(p.bit_offset) * 1000.0  # 比特上下交替的纵向偏移量
        tl = p.total_length_list  # 每个 Q-TQ 蛇形线总长度列表
        cl = p.coupling_length_list  # 每个 TQ 耦合长度列表
        rw = float(p.readout_width) * 1000.0  # 主线端口线宽, 单位 um
        rg = float(p.readout_gap) * 1000.0  # 主线端口线缝, 单位 um
        rw2 = float(p.readout_width2) * 1000.0  # connector/prime 线宽, 单位 um
        rg2 = float(p.readout_gap2) * 1000.0  # connector/prime 线缝, 单位 um
        cw = float(p.cpw_width) * 1000.0  # 比特连接线 CPW 线宽, 单位 um
        cg = float(p.cpw_gap) * 1000.0  # 比特连接线 CPW 线缝, 单位 um
        mid = float(p.mid_length) * 1000.0  # 中间区横向长度, 单位 um

        spacing = 0.1  # Q-TQ 蛇形线默认间距 0.1mm
        ops = dict(fillet=spacing / 2 - 0.001, layer=p.layer2)  # Q-TQ 蛇形线默认圆角约为半间距

        specs = []  # 子组件规格列表
        open_opts = dict(width=_fmt_um(rw), gap=_fmt_um(rg), layer=p.layer)  # 开路端口公共宽缝和层
        open_y = (_parse_um(p.end_to_middle_y_um)
                  if self._midline_connector_x_list_um() is not None else 0.0)
        # 四个接点开路端口: 坐标与原设计一致(±mid/2, 0), 朝向保持原设计
        # (open_l1 '0' / open_l2 '180' / open_r1 '180' / open_r2 '0')。
        # 本组件不旋转, 因此接点的坐标和方向都不随半区旋转改变
        specs.append(('open_l1', OpenToGround,  # 左侧上方/半区主 meander 接入端口
                      dict(_x=-mid / 2.0, _y=open_y, _o=0.0, **open_opts)))  # 位置左端, 朝右
        specs.append(('open_l2', OpenToGround,  # 左侧中线起点端口
                      dict(_x=-mid / 2.0, _y=open_y, _o=180.0, **open_opts)))  # 位置左端, 朝左
        specs.append(('open_r1', OpenToGround,  # 右侧上方/半区主 meander 接入端口
                      dict(_x=mid / 2.0, _y=open_y, _o=180.0, **open_opts)))  # 位置右端, 朝左
        specs.append(('open_r2', OpenToGround,  # 右侧中线终点端口
                      dict(_x=mid / 2.0, _y=open_y, _o=0.0, **open_opts)))  # 位置右端, 朝右
        connector_xs = self._midline_connector_x_list_um()  # 获取分段中线连接器坐标
        if connector_xs is not None:  # 启用分段中线特殊模式
            expected_connectors = n * 2  # 每个 qubit 左右边界各需要一个连接器
            if n < 2:  # 至少两个单元才有中线分段
                raise ValueError(
                    'midline_connector_x_list requires n_units >= 2.')
            if len(connector_xs) != expected_connectors:  # 检查连接器数量
                raise ValueError(
                    'midline_connector_x_list length must equal '
                    'n_units * 2.')
            if connector_xs != sorted(connector_xs):  # 检查坐标严格递增
                raise ValueError(
                    'midline_connector_x_list must be strictly increasing.')
            if not all(-mid / 2.0 < x < mid / 2.0 for x in connector_xs):  # 检查坐标落在中间区内部
                raise ValueError(
                    'midline_connector_x_list values must lie inside '
                    '(-mid_length/2, mid_length/2).')
            specs.extend(self._iter_midline_split_specs(  # 生成分段中线子组件
                n, mid, rw, rg, rw2, rg2, connector_xs))
            return specs  # 分段模式下不生成 qubit/TQ, 直接返回

        if n <= 0:  # 无比特单元时只画 open_l2 到 open_r2 的直线中线
            # 无比特单元时保留原设计: 左 open_l2 -> 右 open_r2 整条直线
            specs.append(('midline', RouteStraight,  # 创建整条直线中线
                          dict(hfss_wire_bonds=False,  # 关闭 HFSS wire bond
                                pin_inputs=Dict(  # 定义中线起止 pin
                                    start_pin=Dict(component=self.sub_name('open_l2'),  # 起点 open_l2
                                                   pin='open'),
                                    end_pin=Dict(component=self.sub_name('open_r2'),  # 终点 open_r2
                                                 pin='open')),
                                layer=p.layer,  # 中线所在层
                                trace_width=_fmt_um(rw), trace_gap=_fmt_um(rg))))  # 中线宽缝

        qubit_base = dict(chip=p.chip2, layer=p.layer2,  # 构建 Transmon_Ring 公共几何参数
                            outer_radius=_fmt_um(float(p.outer_radius) * 1000.0),  # 环外半径
                            inner_radius=_fmt_um(float(p.inner_radius) * 1000.0),  # 环内半径
                            rect_width=_fmt_um(float(p.rect_width) * 1000.0),  # 中央矩形宽度
                            rect_height=_fmt_um(float(p.rect_height) * 1000.0),  # 中央矩形高度
                            rect_rotation=p.rect_rotation,  # 中央矩形旋转角
                            fillet_radius=_fmt_um(float(p.fillet_radius) * 1000.0),  # 环主体圆角
                            JJ_etch_width=_fmt_um(float(p.JJ_etch_width) * 1000.0),  # 结刻蚀宽度
                            JJ_etch_height=_fmt_um(float(p.JJ_etch_height) * 1000.0),  # 结刻蚀高度
                            JJ_etch_center_hole=_fmt_um(float(p.JJ_etch_center_hole) * 1000.0),  # 结中心孔
                            JJ_etch_up1_w=_fmt_um(float(p.JJ_etch_up1_w) * 1000.0),  # 结上臂 1 宽
                            JJ_etch_up1_h=_fmt_um(float(p.JJ_etch_up1_h) * 1000.0),  # 结上臂 1 高
                            JJ_etch_up2_w=_fmt_um(float(p.JJ_etch_up2_w) * 1000.0),  # 结上臂 2 宽
                            JJ_etch_up2_h=_fmt_um(float(p.JJ_etch_up2_h) * 1000.0),  # 结上臂 2 高
                            include_T1=p.include_T1,  # 0° 方向（上）
                            include_T2=p.include_T2,  # 90° 方向（右）
                            include_T3=p.include_T3,  # 180° 方向（下）
                            include_T4=p.include_T4,  # 270° 方向（左）
                            stack_rect_bottom_w=_fmt_um(float(p.stack_rect_bottom_w) * 1000.0),  # 堆叠矩形下宽
                            stack_rect_bottom_h=_fmt_um(float(p.stack_rect_bottom_h) * 1000.0),  # 堆叠矩形下高, 取 CPW 线宽
                            stack_rect_top_w=_fmt_um(float(p.stack_rect_top_w) * 1000.0),  # 堆叠矩形上宽, 取 CPW 线宽
                            stack_rect_top_h=_fmt_um(float(p.stack_rect_top_h) * 1000.0),  # 堆叠矩形上高
                            stack_rect_x_offset=_fmt_um(float(p.stack_rect_x_offset) * 1000.0),  # 堆叠矩形横向偏移
                            T_y_offset=_fmt_um(float(p.T_y_offset) * 1000.0),  # T 形纵向偏移
                            T_gap=_fmt_um(float(p.T_gap) * 1000.0),  # T 形线缝
                            fillet_radius_T=_fmt_um(float(p.fillet_radius_T) * 1000.0),  # T 形圆角
                            T_pin_width=_fmt_um(float(p.T_pin_width) * 1000.0),
                            # 谐振腔耦合 T 形（Tqr，独立参数组）
                            include_Tqr = p.include_Tqr,  # 开关
                            Tqr_angle = p.Tqr_angle,  # 角度（度），相对基础坐标系
                            Tqr_layer = p.layer,  # 图层（可不同于 layer）
                            Tqr_y_offset = p.Tqr_y_offset,
                            Tqr_stack_rect_bottom_w = p.Tqr_stack_rect_bottom_w,
                            Tqr_stack_rect_bottom_h = p.Tqr_stack_rect_bottom_h,
                            Tqr_stack_rect_top_w = _fmt_um(cw),
                            Tqr_stack_rect_top_h = p.Tqr_stack_rect_top_h,
                            Tqr_stack_rect_x_offset = p.Tqr_stack_rect_x_offset,
                            Tqr_T_gap = _fmt_um(cg),
                            Tqr_fillet_radius_T = p.Tqr_fillet_radius_T,
                            Tqr_pin_width = p.Tqr_pin_width,
                            )  # T 形 pin 宽度

        # print(f'qubit_base{qubit_base}')

        connector_len_um = float(p.midline_connector_length) * 1000.0  # 中线连接器长度转 um
        connector_opts = dict(width=_fmt_um(rw2), gap=_fmt_um(rg2),  # 连接器一端使用适配宽缝
                              width0=_fmt_um(rw), gap0=_fmt_um(rg),  # 连接器另一端使用主线宽缝
                              length=_fmt_um(connector_len_um),  # 设置连接器长度
                              chip=p.chip, layer=p.layer,)  # 设置连接器所在层

        connector_opts1 = dict(width=_fmt_um(rw), gap=_fmt_um(rg),  # 连接器一端使用适配宽缝
                              width0=_fmt_um(rw2), gap0=_fmt_um(rg2),  # 连接器另一端使用主线宽缝
                              length=_fmt_um(connector_len_um),  # 设置连接器长度
                              chip=p.chip, layer=p.layer,)  # 设置连接器所在层

        for i in range(n):  # 逐个创建 qubit、TQ、连接器和 Q-TQ 蛇形线
            x_um = start_x + i * spacing_um  # 当前单元的居中 x 坐标
            if (i+1 == 2) or (i+1 == 4) or (i+1 == 6):
                bit_y = bit_offset_um
                tee_ori = 180.0
                qubit_opts = dict(qubit_base, Tqr_angle = '180', include_T1='False', include_T2='False',include_T3='False', include_T4='False',)
            else:
                bit_y = -bit_offset_um
                tee_ori = 0.0
                qubit_opts = dict(qubit_base, Tqr_angle = '0', include_T1='False', include_T2='False',include_T3='False', include_T4='False',)

            # if (i+1 == 1) or (i+1 == 5):
            #     qubit_opts = dict(qubit_opts0,  include_T1='False', include_T2='False',include_T3='False', include_T4='True',)
            # elif (i+1 == 3) or (i + 1 == n):
            #     qubit_opts = dict(qubit_opts0,  include_T1='False', include_T2='True',include_T3='False', include_T4='False',)
            # elif (i+1 == 2) or (i+1 == 4) or (i+1 == 6):
            #     qubit_opts = dict(qubit_opts0, include_T1='False', include_T2='False', include_T3='False', include_T4='False', )
            # else:
            #     qubit_opts = dict(qubit_opts0, include_T1='False', include_T2='True', include_T3='False', include_T4='True',)

            specs.append((f'Q{i + 1}', Transmon_Ring_single_bit_V02,  # 创建当前 qubit 环
                          dict(_x=x_um, _y=bit_y, _o=0.0, **qubit_opts)))  # 设置位置和 qubit 选项
            specs.append((f'TQ{i + 1}_prime', CoupledLineTeePrime,  # 创建当前耦合线 T 型结
                          dict(_x=x_um, _y=0.0, _o=tee_ori,  # 位于主线上并设置朝向
                               coupling_length=_fmt_um(cl[i]),  # 设置当前 TQ 耦合长度
                               prime_width=_fmt_um(rw2),  # 主传输线宽
                               prime_gap=_fmt_um(rg2),  # 主传输线缝
                               open_termination=False, mirror=False, chip=p.chip, layer=p.layer,)))  # 不设开路端、不镜像
            specs.append((f'TQ{i + 1}_second', CoupledLineTeeSecond,  # 创建当前耦合线 T 型结
                          dict(_x=x_um, _y=0.0, _o=tee_ori,  # 位于主线上并设置朝向
                               coupling_length=_fmt_um(cl[i]),  # 设置当前 TQ 耦合长度
                               second_width=_fmt_um(cw),  # 二次线宽
                               second_gap=_fmt_um(cg),  # 二次线缝
                               open_termination=False, mirror=False, chip=p.chip2, layer=p.layer2,)))  # 不设开路端、不镜像

            # CoupledLineTee 横向段左右两端各放一个 connector, 与相邻
            # RouteStraight 相接。connector 方向固定水平, 不随 Tee 朝向旋转。
            left_conn_x = x_um - cl[i] - connector_len_um / 2.0  # TQ 左侧 connector x
            right_conn_x = x_um + cl[i] + connector_len_um / 2.0  # TQ 右侧 connector x
            specs.append((f'conn_l{i + 1}', MyConnector,  # 创建左侧连接器
                          dict(_x=left_conn_x, _y=0.0, _o=0.0,  # 水平放在左侧位置
                               **connector_opts)))  # 合并连接器选项
            specs.append((f'conn_r{i + 1}', MyConnector,  # 创建右侧连接器
                          dict(_x=right_conn_x, _y=0.0, _o=0.0,  # 水平放在右侧位置
                               **connector_opts1)))  # 合并连接器选项

            specs.append((f'meander_Q{i + 1}', RouteMeander,  # 创建 Q-TQ 蛇形连接线
                          dict(total_length=_fmt_um(tl[i]),  # 设置当前蛇形线总长度
                               trace_width=_fmt_um(cw),  # 设置中心导体宽度
                               trace_gap=_fmt_um(cg),  # 设置缝隙宽度
                               hfss_wire_bonds=False,  # 关闭 HFSS wire bond
                               pin_inputs=Dict(  # 定义起止 pin
                                   end_pin=Dict(component=self.sub_name(f'Q{i + 1}'),  # 终点为 qubit 的 T 形 pin
                                                pin='Tqr_pin'),
                                   start_pin=Dict(component=self.sub_name(f'TQ{i + 1}_second'),  # 起点为 TQ 二次线末端
                                                  pin='second_end')),
                               lead=Dict(start_straight=0.1,  # 起点直线段长度
                                         end_straight=0.05,  # 终点直线长度
                                         start_jogged_extension=OrderedDict()),  # 空 jog 扩展
                               meander=Dict(spacing=spacing, asymmetry=0),  # 蛇形间距和不对称量
                               **ops)))  # 合并 Q-TQ 蛇形线圆角选项

        if n > 0:  # 存在比特单元时, 构造正常分段中线
            # 分段中线: 各段 RouteStraight 均通过 connector 与 CoupledLineTee
            # 横向段相接。整个横向跨度仍为 mid_length, 因此
            # RouteStraight + connector + CoupledLineTee 横向段共同组成中线。
            straight_opts = dict(hfss_wire_bonds=False,  # 中线直线段关闭 HFSS wire bond
                                 chip=p.chip, layer=p.layer,  # 中线直线段所在层
                                 trace_width=_fmt_um(rw),  # 中线直线段线宽
                                 trace_gap=_fmt_um(rg))  # 中线直线段线缝
            specs.append(('midline_seg_0', RouteStraight,  # 创建 open_l2 到第一个左侧连接器的直线
                          dict(
                                   pin_inputs=Dict(  # 定义起止 pin
                                   start_pin=Dict(component=self.sub_name('open_l2'),  # 起点 open_l2
                                                  pin='open'),
                                   end_pin=Dict(component=self.sub_name('conn_l1'),  # 终点首个左连接器
                                                pin='c_pin_l')),
                               **straight_opts)))  # 合并直线段选项
            for i in range(1, n):  # 创建相邻 TQ 之间的中间直线段
                specs.append((f'midline_seg_{i}', RouteStraight,  # 每段直线连接右连接器和下一左连接器
                              dict(
                                       pin_inputs=Dict(  # 定义起止 pin
                                       start_pin=Dict(component=self.sub_name(f'conn_r{i}'),  # 起点当前右连接器
                                                      pin='c_pin_r'),
                                       end_pin=Dict(component=self.sub_name(f'conn_l{i + 1}'),  # 终点下一左连接器
                                                    pin='c_pin_l')),
                                   **straight_opts)))  # 合并直线段选项
            specs.append((f'midline_seg_{n}', RouteStraight,  # 创建最后一个右连接器到 open_r2 的直线
                          dict(
                                   pin_inputs=Dict(  # 定义起止 pin
                                   start_pin=Dict(component=self.sub_name(f'conn_r{n}'),  # 起点最后右连接器
                                                  pin='c_pin_r'),
                                   end_pin=Dict(component=self.sub_name('open_r2'),  # 终点 open_r2
                                                pin='open')),
                               **straight_opts)))  # 合并直线段选项
        return specs  # 返回所有子组件规格