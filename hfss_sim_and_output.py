from qiskit_metal.qlibrary.user_components.save_load import *
from qiskit_metal.qlibrary.user_components.hfss_simulation import *
from qiskit_metal.qlibrary.user_components.hfss_materials_reactance import *
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from numpy.polynomial.polynomial import Polynomial
from scipy.optimize import curve_fit
import os

from qiskit_metal.analyses.quantization.lom_core_analysis import CompositeSystem, Cell, Subsystem, QuantumSystemRegistry
from scipy.constants import speed_of_light as c_light
import math

def gui_gds(design=None, path=None, name=None,
                mask = {'main': [1,]},
                view1 = {'main': {1: False,}, },
                view2 = {'main': {1: False,}, },
                ):

    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)  # 创建目录

    a_gds = design.renderers.gds
    a_gds.options['short_segments_to_not_fillet'] = 'True'
    a_gds.options['fabricate'] = 'True'
    scale_fillet = 2.0
    a_gds.options['check_short_segments_by_scaling_fillet'] = scale_fillet

    a_gds.options.negative_mask = mask
    a_gds.options.cheese.view_in_file = view1
    a_gds.options.no_cheese.view_in_file = view2

    # # 平面示例
    # a_gds.options.negative_mask = {'main': [1, 3]}
    # a_gds.options.cheese.view_in_file = {'main': {1: False, 3: False, 4: False,}, }
    # a_gds.options.no_cheese.view_in_file = {'main': {1: False, 3: False, 4: False,}, }
    #
    # # 倒装焊示例
    # a_gds.options.negative_mask = {'C_chip': [1, ], 'Q_chip': [2, ]}
    # a_gds.options.cheese.view_in_file = {'C_chip': {1: False, }, 'Q_chip': {2: False, }, }
    # a_gds.options.no_cheese.view_in_file = {'C_chip': {1: False}, 'Q_chip': {2: False},}

    a_gds.export_to_gds(path+name+'.gds')

# gui_gds(design=design, path=f'output/', name =Layout_name, mask = {'main': [1, 3]},
#                 view1 = {'main': {1: False, 3: False, 4: False,}, },
#                 view2 = {'main': {1: False, 3: False, 4: False,}, },)


def export_json(design, folder_name = 'data', name = '100bits_coupler_V1_01', ):

    # folder_name = 'data'
    components_list= None
    # Check if the folder exists
    if not os.path.exists(folder_name):
        # Create the folder if it does not exist
        os.makedirs(folder_name)
        print(f"Folder '{folder_name}' created.")

    # name = '100bits_V1.00'
    path_json = f'{folder_name}/{name}.json'

    save_json(design, path_json, component_id_list=components_list)
    print(f"{name}.json created.")
# export_json(design=design, folder_name = 'output', name = Layout_name)


def q3d_sim(design, num=0, passes = 17, name = '',
            components=None,
            open_terminations=None,
            flip_chip=False,
            ):
    # Q3D仿真
    q3d_qres = LOManalysis(design, "q3d")
    q3d = q3d_qres.sim.renderer
    q3d.start()
    buffer_width_mm = 0.20
    q3d.options['x_buffer_width_mm'] = buffer_width_mm  # Buffer between max/min x and edge of ground plane, in mm
    q3d.options['y_buffer_width_mm'] = buffer_width_mm  # Buffer between max/min y and edge of ground plane, in mm

    if (components == None) & ( open_terminations == None):
        components=[f'Q{num}', f'R{num}',
                            f'cpw{num}'
                            ]
        open_terminations=[
                            (f'R{num}','readout'),
                            (f'cpw{num}','start'),
                            (f'cpw{num}','end')
                            ]
    q3d_qres.sim.setup.max_passes = passes
    q3d_qres.sim.setup.percent_error = 0.005
    q3d_qres.sim.run(name = name, components=components, open_terminations=open_terminations)
    # print(q3d_qres.sim.capacitance_matrix)

    return q3d_qres


def q3d_sim_with_ground_edge_sheet(design, num=0, passes=17, name='',
                                   components=None, open_terminations=None,
                                   edge='x_max', z_overlap_mm=0,
                                   edge_sheet_name=None,
                                   buffer_width_mm=0.20):
    """Run a Q3D capacitance simulation with an edge metal sheet.

    This is the same workflow as ``q3d_sim``, except that a zero-thickness
    vertical sheet (assigned as a thin conductor) is added along one outer
    edge of the two ground planes after the geometry is rendered but before
    the Q3D analysis runs.

    Args:
        design: Flip-chip QDesign object.
        num: Legacy qubit/resonator number used when ``components`` and
            ``open_terminations`` are both None.
        passes: Q3D maximum number of passes.
        name: Q3D design name.
        components: Components to render.
        open_terminations: Open pin tuples passed to the Q3D renderer.
        edge: Which ground-plane edge to bridge. See
            ``add_flipchip_ground_edge_sheet`` for accepted values.
        z_overlap_mm: Extra overlap in Z beyond each ground plane, in mm.
        edge_sheet_name: Optional Ansys object name for the edge sheet. When
            None, it is derived from ``name``.
        buffer_width_mm: Ground-plane buffer around the rendered geometry.

    Returns:
        LOManalysis: The Q3D analysis object after rendering and analysis.
    """
    from qiskit_metal.qlibrary.user_components.simulation.hfss_simulation_utils import (
        add_flipchip_ground_edge_sheet,
    )

    q3d_qres = LOManalysis(design, "q3d")
    q3d = q3d_qres.sim.renderer
    q3d.start()

    q3d.options['x_buffer_width_mm'] = buffer_width_mm
    q3d.options['y_buffer_width_mm'] = buffer_width_mm

    if components is None and open_terminations is None:
        components = [f'Q{num}', f'R{num}', f'cpw{num}']
        open_terminations = [
            (f'R{num}', 'readout'),
            (f'cpw{num}', 'start'),
            (f'cpw{num}', 'end'),
        ]

    q3d_qres.sim.setup.max_passes = passes
    q3d_qres.sim.setup.percent_error = 0.005
    q3d_qres.sim.clear_data()

    if edge_sheet_name is None:
        edge_sheet_name = f'{name}_ground_edge_sheet' if name else 'ground_edge_sheet'

    def patched_assign_nets():
        add_flipchip_ground_edge_sheet(
            design,
            q3d,
            edge=edge,
            z_overlap_mm=z_overlap_mm,
            name=edge_sheet_name,
        )
        q3d.boundaries.AutoIdentifyNets()

    original_assign_nets = q3d.assign_nets
    q3d.assign_nets = patched_assign_nets
    try:
        q3d_qres.sim._render(
            name=name,
            solution_type='capacitive',
            selection=components,
            open_pins=open_terminations,
            box_plus_buffer=True,
            vars_to_initialize={},
        )
    finally:
        q3d.assign_nets = original_assign_nets

    q3d_qres.sim._analyze()
    return q3d_qres

# q3d_qres = q3d_sim(design, num=1, passes = 2, name = 'Q01'，
#             components=None,
#             open_terminations=None,
#             )
# q3d_qres.sim.close()


def eig_sim(design=None, num=0, name = '', Lj = 10,
                n_modes = 2, passes = 17,
                selection = ['Q1', 'R1', 'cpw1'],
                port_list = [(f'cpw1', 'start', 50), (f'cpw1','end', 50)],
                render_ignored_jjs = [(f'Q1', 'rect_jj'),],

                # 自定义材质参数
                use_custom_material=True,
                material_name='sapphire1',
                material_permittivity=('9.3', '9.3', '11.5'),

                # Impedance Boundary 参数
                use_impedance_boundary=True,
                impedance_resistance='0',
                impedance_reactance='0.00135',
                inf_ground_plane=True,

                chip="main",
                ):

    # 本征模式仿真
    eig_qres = EPRanalysis(design, "hfss")
    hfss = eig_qres.sim.renderer
    hfss.start()
    sim_design = hfss.new_ansys_design(f'{name}_eig', 'eigenmode')
    Num_edge = 100 * 1e-3
    hfss.options['x_buffer_width_mm'] = Num_edge
    hfss.options['y_buffer_width_mm'] = Num_edge

    # if (render_ignored_jjs  != None) :
    #     render_ignored_jjs = [(f'Q{num}', 'rect_jj'),]
    #     # eig_qres.setup.junctions.jj.rect = f'JJ_rect_Q{num}_rect_jj'
    #     # eig_qres.setup.junctions.jj.line = f'JJ_Lj_Q{num}_rect_jj_'
    for name, suffix in render_ignored_jjs:
        jj = eig_qres.setup.junctions.jj
        jj.rect = f'JJ_rect_{name}_{suffix}'
        jj.line = f'JJ_Lj_{name}_{suffix}_'

    hfss.render_design(
                    selection=selection,
                    open_pins=[],
                    port_list=port_list,
                    jj_to_port=[],
                    ignored_jjs=render_ignored_jjs,
                    box_plus_buffer=True)

    pinfo = hfss.pinfo
    setup = hfss.pinfo.setup
    setup.n_modes = n_modes
    passes = passes
    setup.passes = passes
    setup.delta_f = 0.005
    setup.min_freq = '1GHz'
    pinfo.design.set_variable('Lj', f'{Lj} nH')
    pinfo.design.set_variable('Cj', '0 fF')

    # 获取 HFSS 接口对象
    oProject = hfss.pinfo.project._project
    oDesign = hfss.pinfo.design._design
    oEditor = oDesign.SetActiveEditor("3D Modeler")
    oModule = oDesign.GetModule("BoundarySetup")
    oDefinitionManager = oProject.GetDefinitionManager()

    # ── apply_material ──────────────────────────
    if use_custom_material:
        apply_custom_material(oProject, oDesign,
                                material_name=material_name,
                                material_permittivity=material_permittivity,
                                chip=chip,
                                )

    # ── Impedance Boundary ──────────────────────
    if use_impedance_boundary:
        apply_impedance_boundary(oDesign,
                                impedance_resistance=impedance_resistance,
                                impedance_reactance=impedance_reactance,
                                inf_ground_plane=inf_ground_plane,
                                )

    return eig_qres

# eig_qres = eig_sim(design=design, num=0, n_modes = 2, passes = 17, name = Layout_name + '_Test01', Lj = 10,
#                     selection = [f'Q{num}', f'TQ{num}', f'meanderQ{num}',],
#                     port_list = [(f'TQ{num}', 'prime_start', 50), (f'TQ{num}', 'prime_end', 50),],
#                     # render_ignored_jjs =  [(f'Q1', 'rect_jj'),],
#                     use_custom_material=True,
#                     material_name='sapphire1',
#                     material_permittivity=('9.3', '9.3', '11.5'),
#                     use_impedance_boundary=True,
#                     impedance_resistance='0',
#                     impedance_reactance='0.0026',
#                     inf_ground_plane=True,
#                     )
# eig_qres.sim.close()

def driven_sim(design=None, num=0, Lj = 10,
                selection = ['Q1', 'R1', 'cpw1'],
                port_list = [(f'cpw1', 'start', 50), (f'cpw1','end', 50)],
                render_ignored_jjs = [(f'Q1', 'rect_jj'),],

                # 自定义材质参数
                use_custom_material=True,
                material_name='sapphire1',
                material_permittivity=('9.3', '9.3', '11.5'),

                # Impedance Boundary 参数
                use_impedance_boundary=True,
                impedance_resistance='0',
                impedance_reactance='0.00135',
                inf_ground_plane=True,

                chip="main",  # "C_chip, Q_chip"

                start_ghz=2.0, stop_ghz=12.0, count=1001,
                passes = 17, name = '', import_mesh = False,
                ):

    # 驱动模式仿真
    driven_qres = EPRanalysis(design, "hfss")
    hfss = driven_qres.sim.renderer
    hfss_renderer = design.renderers.hfss
    hfss_renderer.start()
    hfss_renderer.new_ansys_design(f'{name}'+'_driven', 'drivenmodal')  # 创建DrivenModal设计
    oDesign = hfss_renderer.pinfo.design._design
    oDesign.SetSolutionType("HFSS Modal Network",
                            [
                                "NAME:Options",
                                "EnableAutoOpen:=", False
                            ])
    Num_edge = 100 * 1e-3
    hfss.options['x_buffer_width_mm'] = Num_edge
    hfss.options['y_buffer_width_mm'] = Num_edge

    # # 处理忽略的约瑟夫森结（如果有）
    # if render_ignored_jjs is not None:
    #     for name_jj, suffix in render_ignored_jjs:
    #         jj = driven_qres.setup.junctions.jj
    #         jj.rect = f'JJ_rect_{name_jj}_{suffix}'
    #         jj.line = f'JJ_Lj_{name_jj}_{suffix}_'

    # 渲染设计（包括端口、选择、空气盒等）
    hfss.render_design(
        selection=selection,
        open_pins=[],
        port_list=port_list,  # 驱动模式必须定义端口
        jj_to_port=[],
        ignored_jjs=render_ignored_jjs,
        box_plus_buffer=True
    )

    # 驱动模式求解设置
    pinfo = hfss.pinfo
    setup = pinfo.setup
    setup.solution_freq = '5GHz'  # 求解频率（根据你的结构修改）
    setup.max_passes = passes  # 最大迭代次数
    setup.max_delta_s = 0.005  # S参数收敛误差（典型值0.02）

    import inspect
    sig = inspect.signature(setup.insert_sweep)
    print(sig)

    # 扫频设置（例如插值扫频）
    setup.insert_sweep(start_ghz=start_ghz, stop_ghz=stop_ghz, count=count,
                        # ghz=0.01,
                        name='Sweep1', type='Interpolating', save_fields=False)

    # sweep = setup.insert_sweep('Sweep1')
    # sweep.type = 'Interpolating'
    # sweep.range = ('4GHz', '8GHz', '0.01GHz')
    # sweep.save_fields = False

    # # 设置变量（如果需要）
    # pinfo.design.set_variable('Lj', f'{Lj} nH')
    # pinfo.design.set_variable('Cj', '0 fF')


    # 获取 HFSS 接口对象
    oProject = hfss.pinfo.project._project
    oDesign = hfss.pinfo.design._design
    oEditor = oDesign.SetActiveEditor("3D Modeler")
    oModule = oDesign.GetModule("BoundarySetup")
    oDefinitionManager = oProject.GetDefinitionManager()

    # ── apply_material ──────────────────────────
    if use_custom_material:
        apply_custom_material(oProject, oDesign,
                                material_name=material_name,
                                material_permittivity=material_permittivity,
                                chip=chip,
                                )

    # ── Impedance Boundary ──────────────────────
    if use_impedance_boundary:
        apply_impedance_boundary(oDesign,
                                impedance_resistance=impedance_resistance,
                                impedance_reactance=impedance_reactance,
                                inf_ground_plane=inf_ground_plane,
                                )
    if import_mesh is True:
        oDesign = oProject.SetActiveDesign(name+"_driven")
        oModule = oDesign.GetModule("AnalysisSetup")
        oModule.EditSetup("Setup",
                          [
                              "NAME:Setup",
                              "SolveType:="	, "Single",
                              "Frequency:="		, "5GHz",
                              "MaxDeltaS:="		, 0.002,
                              "UseMatrixConv:="	, False,
                              "MaximumPasses:="	, passes,
                              "MinimumPasses:="	, passes,
                              "MinimumConvergedPasses:=", passes,
                              "PercentRefinement:="	, 30,
                              "IsEnabled:="		, True,
                              [
                                  "NAME:MeshLink",
                                  "ImportMesh:="		, True,
                                  "Project:="		, "This Project*",
                                  "Product:="		, "HFSS",
                                  "Design:="		, name+"_eig",
                                  "Soln:="		, "Setup : LastAdaptive",
                                  [
                                      "NAME:Params",
                                      "Cj:="			, "0fF",
                                      "Lj:="			, "10nH"
                                  ],
                                  "ForceSourceToSolve:="	, False,
                                  "PreservePartnerSoln:="	, True,
                                  "PathRelativeTo:="	, "TargetProject",
                                  "ApplyMeshOp:="		, True,
                                  "AdaptPort:="		, False
                              ],
                              "BasisOrder:="		, -1,
                              "DoLambdaRefine:="	, False,
                              "DoMaterialLambda:="	, True,
                              "SetLambdaTarget:="	, False,
                              "Target:="		, 0.6667,
                              "UseMaxTetIncrease:="	, False,
                              "PortAccuracy:="	, 2,
                              "UseABCOnPort:="	, False,
                              "SetPortMinMaxTri:="	, False,
                              "DrivenSolverType:="	, "Direct Solver",
                              "EnhancedLowFreqAccuracy:=", False,
                              "SaveRadFieldsOnly:="	, False,
                              "SaveAnyFields:="	, True,
                              "IESolverType:="	, "Auto",
                              "LambdaTargetForIESolver:=", 0.15,
                              "UseDefaultLambdaTgtForIESolver:=", True,
                              "IE Solver Accuracy:="	, "Balanced",
                              "InfiniteSphereSetup:="	, ""
                          ])
# driven_sim(design=design, num=num, Lj = 10,
#                 selection = ['Q1', 'R1', 'cpw1'],
#                 port_list = [(f'cpw1', 'start', 50), (f'cpw1','end', 50)],
#                 render_ignored_jjs = [(f'Q1', 'rect_jj'),],
#
#                 # 自定义材质参数
#                 use_custom_material=True,
#                 material_name='sapphire1',
#                 material_permittivity=('9.3', '9.3', '11.5'),
#
#                 # Impedance Boundary 参数
#                 use_impedance_boundary=True,
#                 impedance_resistance='0',
#                 impedance_reactance='0.00135',
#                 inf_ground_plane=True,
#
#                 chip="main",  # "C_chip, Q_chip"
#
#                 start_ghz=2.0, stop_ghz=12.0, count=1001,
#                 passes = 17, name = '', import_mesh = True,
#                 )


# 梯度算法迭代谐振腔长度
def gradient_target_length(f_targ_list = None, f_sim_list = None, length_sim_list = None,
                        epsilon_0 = 10, name_x = '目标频率(GHz)', name_y = '预测长度(um)',
                        ):
    if len(f_sim_list) == 0:
        print(f'未找到需预测的参考数据。')
        return 0

    import math
    length_guess_list = []

    for i in range(len(f_targ_list)):
        length_targ_cal = 3 * 1e8 / (4 * math.sqrt(epsilon_0+1) * f_targ_list[i] * 1e9) * 1e6
        length_sim_cal = 3 * 1e8 / (4 * math.sqrt(epsilon_0+1) * f_sim_list[i] * 1e9) * 1e6
        length_guess = length_sim_list[i] + (length_targ_cal - length_sim_cal)
        length_guess_list.append(length_guess)
    # 创建一个 DataFrame
    df = pd.DataFrame({
        name_x: f_targ_list,
        name_y: length_guess_list,
    })
    display(df)
    print(f'length_guess_list = {length_guess_list}')

    # 绘制拟合结果图
    plt.figure(figsize=(10, 6))
    plt.scatter(f_sim_list, length_sim_list, color='red', label='仿真值', marker='o', s=60)
    plt.scatter(f_targ_list, length_guess_list, color='blue', label=f'预测值', marker='*', s=120)
    # 设置图表标题和标签
    plt.title(f'{name_x}与{name_y}的关系', fontsize=14)
    plt.xlabel(name_x, fontsize=12)
    plt.ylabel(name_y, fontsize=12)
    plt.legend(fontsize=10)
    # 设置中文显示
    plt.rcParams['font.sans-serif'] = ['SimHei']  # 设置字体为黑体
    plt.rcParams['axes.unicode_minus'] = False  # 正确显示负号
    # 显示图表
    plt.grid(True)
    plt.show()

    return length_guess_list
# length_guess_list = gradient_target_length(f_targ_list = None, f_sim_list = None, length_sim_list = None,
#                         epsilon_0 = 10, name_x = '目标频率(GHz)', name_y = '预测长度(um)',
#                         )

def data_fit(frequencies, lengths, degree=3, method='polynomial',
                name_x='谐振腔频率 (GHz)', name_y='谐振腔长度 (um)'):

    # 根据 method 选择拟合方式，最终得到一个可调用的 poly_fit 对象
    if method == 'polynomial':
        from numpy.polynomial import Polynomial
        poly_fit = Polynomial.fit(frequencies, lengths, degree)
    elif method == 'exponential':
        def exp_func(x, a, b):
            return a * np.exp(-b * x)   # b > 0
        # 提供合理的初始猜测
        p0 = [max(lengths), 0.001]
        popt, _ = curve_fit(exp_func, frequencies, lengths, p0=p0)
        poly_fit = lambda x: exp_func(x, *popt)
    # 可以继续添加其他方法...
    else:
        raise ValueError(f"不支持的 method: {method}")

    # 生成预测数据
    frequencies_pred = np.linspace(min(frequencies), max(frequencies), 100)
    lengths_pred = poly_fit(frequencies_pred)

    # 绘制拟合结果图
    plt.figure(figsize=(10, 6))
    plt.scatter(frequencies, lengths, color='red', label='实际数据')
    plt.plot(frequencies_pred, lengths_pred, color='blue', label=f'{degree}阶多项式拟合')

    # 设置图表标题和标签
    plt.title(f'{name_x}与{name_y}的关系', fontsize=14)
    plt.xlabel(name_x, fontsize=12)
    plt.ylabel(name_y, fontsize=12)
    plt.legend(fontsize=10)

    # 设置中文显示
    plt.rcParams['font.sans-serif'] = ['SimHei']  # 设置字体为黑体
    plt.rcParams['axes.unicode_minus'] = False  # 正确显示负号

    # 显示图表
    plt.grid(True)
    plt.show()

def data_predict(frequencies, lengths, target_frequencies, degree=2, method='polynomial',
                 name_x='谐振腔频率 (GHz)', name_y='谐振腔长度 (um)',
                 title='',
                 save_fig=True,          # 新增：是否保存图形
                 fig_name=None):         # 新增：自定义图片文件名（不含扩展名）

    frequencies = np.asarray(frequencies)
    lengths = np.asarray(lengths)
    target_frequencies = np.asarray(target_frequencies)

    # ---------- 拟合部分（不变）----------
    if method == 'polynomial':
        from numpy.polynomial import Polynomial
        poly_fit_freq_to_length = Polynomial.fit(frequencies, lengths, degree)
    elif method == 'exponential':
        from scipy.optimize import curve_fit
        def exp_func(x, a, b, c):
            return a * np.exp(-b * x) + c
        # 初始值：a 取数据幅度（max-min），b 取一个合理正数，c 取最小值（或0）
        p0 = [max(lengths) - min(lengths), 0.001, min(lengths)]
        popt, _ = curve_fit(exp_func, frequencies, lengths, p0=p0)
        poly_fit_freq_to_length = lambda x: exp_func(x, *popt)
    else:
        raise ValueError(f"不支持的 method: {method}")

    frequencies_for_pred = np.linspace(min(frequencies), max(frequencies), 100)
    predicted_lengths = poly_fit_freq_to_length(target_frequencies)

    # ---------- 绘图 ----------
    plt.figure(figsize=(10, 6))
    plt.scatter(frequencies, lengths, color='red', label='实际数据')
    plt.plot(frequencies_for_pred, poly_fit_freq_to_length(frequencies_for_pred),
             color='blue', label=f'{degree}阶多项式拟合')
    plt.scatter(target_frequencies, predicted_lengths, color='green',
                label='预测数据', zorder=5)

    plt.title(f'{title}{name_x}与{name_y}的关系', fontsize=14)
    plt.xlabel(name_x, fontsize=12)
    plt.ylabel(name_y, fontsize=12)
    plt.legend(fontsize=10)

    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False

    plt.grid(True)

    # ---------- 新增：保存图形 ----------
    if save_fig:
        # 确保保存目录存在（原函数已有创建，这里保证）
        save_dir = os.path.join('data', 'subfolder')
        # save_dir = 'data'
        os.makedirs(save_dir, exist_ok=True)

        # 确定文件名
        if fig_name is None:
            fig_name = title
        fig_path = os.path.join(save_dir, f'{fig_name}.png')
        plt.savefig(fig_path, dpi=300, bbox_inches='tight')
        print(f"图形已保存至：{fig_path}")

    plt.show()   # 显示图形

    # ---------- 输出和保存 CSV（原代码不变）----------
    print(f'预测目标{name_x}为：{target_frequencies.tolist()}。')
    print(f'对应{name_y}为：{np.round(predicted_lengths, 7).tolist()} .')

    df = pd.DataFrame({
        name_x: target_frequencies,
        name_y: predicted_lengths
    })

    # 建议统一使用 os.path.join，避免硬编码反斜杠
    save_dir = os.path.join('data', 'subfolder')
    # save_dir = 'data'
    os.makedirs(save_dir, exist_ok=True)
    csv_path = os.path.join(save_dir, f'{title}_{name_x}_{name_y}.csv')
    df.to_csv(csv_path, index=False)

    display(df)
    return predicted_lengths

# # 示例
# predicted_lengths = data_predict(frequencies=frequencies, lengths=lengths, target_frequencies=target_frequencies, degree = 2,
#                                     method='polynomial', name_x = name_x, name_y = name_y,
#                                     )
# predicted_lengths = data_predict(frequencies=frequencies, lengths=lengths, target_frequencies=target_frequencies, degree = 2,
#                                     method = 'exponential', name_x = name_x, name_y = name_y,
#                                     )

def add_boundary(design=None, objects=None,
                # Impedance Boundary 参数
                use_impedance_boundary=True,
                impedance_resistance='0',
                impedance_reactance='0.0026',
                inf_ground_plane=True,
                ):

    # 本征模式仿真
    eig_qres = EPRanalysis(design, "hfss")
    hfss = eig_qres.sim.renderer

    # 获取 HFSS 接口对象
    oProject = hfss.pinfo.project._project
    oDesign = hfss.pinfo.design._design

    # ── Impedance Boundary ──────────────────────
    if use_impedance_boundary:
        add_impedance_boundary(oDesign, objects,
                                impedance_resistance=impedance_resistance,
                                impedance_reactance=impedance_reactance,
                                inf_ground_plane=inf_ground_plane,
                                )

def add_boundary_pec_replace(design=None,
                # Impedance Boundary 参数
                use_impedance_boundary=True,
                impedance_resistance='0',
                impedance_reactance='0.0026',
                inf_ground_plane=True,
                ):

    # 本征模式仿真
    eig_qres = EPRanalysis(design, "hfss")
    hfss = eig_qres.sim.renderer

    # 获取 HFSS 接口对象
    oProject = hfss.pinfo.project._project
    oDesign = hfss.pinfo.design._design

    # ── Impedance Boundary ──────────────────────
    if use_impedance_boundary:
        apply_impedance_boundary(oDesign,
                                impedance_resistance=impedance_resistance,
                                impedance_reactance=impedance_reactance,
                                inf_ground_plane=inf_ground_plane,
                                )

    return eig_qres

def eigenmode_change_passes(design=None, name_list=None, passes=20):

    # 初始化仿真
    eig_qres = EPRanalysis(design, "hfss")
    hfss = eig_qres.sim.renderer

    # 连接HFSS
    hfss.connect_ansys()

    # 获取工程中所有design
    existing_designs = hfss.pinfo.project.get_design_names()

    if name_list == None:
        name_list = existing_designs

    # 用于保存结果的列表
    result_list = []

    # 遍历每个目标design
    for item in name_list:
        # print(f'item={item}')
        if item in existing_designs:
            # 连接到当前 item 对应的design（这里修复了你的bug！）
            hfss.connect_ansys_design(item)
            print(f'item={item}')

            # 获取 HFSS 接口对象
            oProject = hfss.pinfo.project._project
            oDesign = hfss.pinfo.design._design
            oModule = oDesign.GetModule("AnalysisSetup")
            oModule.EditSetup("Setup",
                              [
                                  "NAME:Setup",
                                  "MinimumFrequency:=", "1GHz",
                                  "NumModes:="	, 2,
                                  "MaxDeltaFreq:="	, 0.005,
                                  "ConvergeOnRealFreq:="	, True,
                                  "MaximumPasses:="	, passes,
                                  "MinimumPasses:="	, 1,
                                  "MinimumConvergedPasses:=", 1,
                                  "PercentRefinement:="	, 30,
                                  "IsEnabled:="		, True,
                                  [
                                      "NAME:MeshLink",
                                      "ImportMesh:="		, False
                                  ],
                                  "BasisOrder:="		, -1,
                                  "DoLambdaRefine:="	, True,
                                  "DoMaterialLambda:="	, True,
                                  "SetLambdaTarget:="	, False,
                                  "Target:="		, 0.4,
                                  "UseMaxTetIncrease:="	, False
                              ])

            # oDesign.AnalyzeAll()
    oProject.Save()
# eigenmode_change_passes(design=design, name_list=name_list, passes=20)

def get_design_frequency_data(design, name_list=None, chip=['Q_chip', 'C_chip']):
    # 初始化仿真
    eig_qres = EPRanalysis(design, "hfss")
    eig_qres.dissipatives = {
        'dielectrics_bulk': chip  # 使用你的实际物体名
        # 如果你不需要其他类型的耗散，可以不写，或者显式写空列表
        # 'dielectric_surfaces': [],
        # 'resistive_surfaces': [],
        # 'seams': []
    }
    hfss = eig_qres.sim.renderer

    # 连接HFSS
    hfss.connect_ansys()

    # 获取工程中所有design
    existing_designs = hfss.pinfo.project.get_design_names()

    if name_list==None:
        name_list = existing_designs

    # 用于保存结果的列表
    result_list = []

    # 遍历每个目标design
    for item in name_list:
        if item in existing_designs:
            # 连接到当前 item 对应的design
            hfss.connect_ansys_design(item)

            # 获取频率数据
            frequencies = eig_qres.get_frequencies()
            print(f'frequencies = {frequencies}')

            # ===================== 筛选 4 - 8GHz =====================
            mask = (frequencies['Freq. (GHz)'] >= 4) & (frequencies['Freq. (GHz)'] <= 8)
            filtered = frequencies[mask]

            freq_val = None
            q_val = None

            # 如果有符合条件的数据，取第一个
            if not filtered.empty:
                freq_val = filtered['Freq. (GHz)'].iloc[0]
                q_val = filtered['Quality Factor'].iloc[0]

            # 将结果加入列表
            result_list.append({
                "Design Name": item,
                "Freq. (GHz)": freq_val,
                "Quality Factor": q_val
            })

    # 转换成表格 DataFrame
    data = pd.DataFrame(result_list)
    display(data)
    if len(data) == 0:
        print('未找到匹配的频率数据。')
        return [], []
    f_sim_list = data["Freq. (GHz)"].tolist()
    Q_sim_list = data["Quality Factor"].tolist()
    print(f'f_sim_list = {f_sim_list}')
    print(f'Q_sim_list = {Q_sim_list}')

    return f_sim_list, Q_sim_list
# f_sim_list, Q_sim_list = get_design_frequency_data(design=design, name_list=name_list)

def extract_eigenmodes_in_band(abs_path, fmin=4.0, fmax=8.0):
    """
    从 Ansys 本征模数据文件中提取最后两行，仅保留频率在 [fmin, fmax] 范围内的模式。

    参数:
        abs_path (str): 文件路径（包含文件名）。
        fmin, fmax (float): 频率范围，单位 GHz，默认 4～8 GHz。

    返回:
        (freqs, Qs): 两个列表，仅包含符合条件的模式的频率 (GHz) 和 Q 值。
                    如果没有符合的模式，两个列表均为空。
    """
    with open(abs_path, 'r') as f:
        lines = f.readlines()

    # 去除注释行和空行
    data_lines = []
    for line in lines:
        stripped = line.strip()
        if stripped and not stripped.startswith('#'):
            data_lines.append(stripped)

    # 从最后一行开始向前遍历
    for line in reversed(lines):
        stripped = line.strip()
        if not stripped:          # 跳过空行
            continue
        if stripped.startswith('#'):
            # 遇到注释行（比如 "# ----------" 分隔线），停止继续向上
            break
        # 否则是有效数据行
        parts = stripped.split()
        # 根据示例格式：序号  频率实部 + 虚部   Q值
        # 频率实部在 parts[1]，Q 值在 parts[-1]
        freq = float(parts[1])
        q = float(parts[-1])
        # print(f'freq = {freq}, q = {q}')
        if (fmin <= freq <= fmax) and (q > 500):
            return freq, q

    # 没有找到
    return None, None

def eigen_data_output(design, name_list=None,  eigen_save_path = fr'output\eigen_results',
                        fmin=4.0, fmax=8.0,
                        ):
    # 初始化仿真
    eig_qres = EPRanalysis(design, "hfss")
    hfss = eig_qres.sim.renderer
    # hfss.start()

    # 连接HFSS
    hfss.connect_ansys()

    # 获取工程中所有design
    existing_designs = hfss.pinfo.project.get_design_names()

    if name_list==None:
        name_list = existing_designs
    # print(f'name_list = {name_list}')

    # 用于保存结果的列表
    result_list = []

    # 遍历每个目标design
    for item in name_list:
        if item in existing_designs:
            # 连接到当前 item 对应的design（这里修复了你的bug！）
            hfss.connect_ansys_design(item)

            # 获取接口对象
            oProject = hfss.pinfo.project._project
            oDesign = hfss.pinfo.design._design
            oModule = oDesign.GetModule("Solutions")

            # 构建完整的文件路径（目录 + 文件名）
            csv_path = os.path.join(eigen_save_path, f"{item}.csv")
            abs_path = os.path.abspath(csv_path)
            os.makedirs(os.path.dirname(abs_path), exist_ok=True)
            # print(f'abs_pat = {abs_path}')

            oModule.ExportEigenmodes("Setup : LastAdaptive", "Cj=\\'0fF\\' Lj=\\'10nH\\'", abs_path)
            print(f'abs_pat = {abs_path}')
            fr, q = extract_eigenmodes_in_band(abs_path, fmin=fmin, fmax=fmax)

            # 将结果加入列表
            result_list.append({
                "Design Name": item,
                "Freq. (GHz)": fr,
                "Quality Factor": q
            })

    # 转换成表格 DataFrame
    data = pd.DataFrame(result_list)
    display(data)
    if len(data) == 0:
        print('未找到匹配的频率数据。')
        return [], []
    f_sim_list = data["Freq. (GHz)"].tolist()
    Q_sim_list = data["Quality Factor"].tolist()
    print(f'f_sim_list = {f_sim_list}')
    print(f'Q_sim_list = {Q_sim_list}')

    return f_sim_list, Q_sim_list
# f_sim_list, Q_sim_list = eigen_data_output(design=design, name_list=name_list,  eigen_save_path = 'output\eigen_results')

def q3d_change_passes(design=None, name_list=None, passes=20):


    # 初始化仿真
    q3d_qres = LOManalysis(design, "q3d")
    q3d = q3d_qres.sim.renderer

    # 连接q3d
    q3d.connect_ansys()

    # 获取工程中所有design
    existing_designs = q3d.pinfo.project.get_design_names()

    if name_list == None:
        name_list = existing_designs

    # 用于保存结果的列表
    result_list = []

    # 遍历每个目标design
    for item in name_list:
        if item in existing_designs:
            # 连接到当前 item 对应的design（这里修复了你的bug！）
            q3d.connect_ansys_design(item)

            # 获取 q3d 接口对象
            oProject = q3d.pinfo.project._project
            oDesign = q3d.pinfo.design._design
            oModule = oDesign.GetModule("AnalysisSetup")
            oModule.EditSetup("Setup",
                              [
                                  "NAME:Setup",
                                  "AdaptiveFreq:=", "5GHz",
                                  "SaveFields:="	, False,
                                  "Enabled:="		, True,
                                  [
                                      "NAME:Cap",
                                      "MaxPass:="		, passes,
                                      "MinPass:="		, passes,
                                      "MinConvPass:="		, passes,
                                      "PerError:="		, 0.005,
                                      "PerRefine:="		, 30,
                                      "AutoIncreaseSolutionOrder:=", True,
                                      "SolutionOrder:="	, "High",
                                      "Solver Type:="		, "Iterative"
                                  ],
                                  "EnableTransitionRegionSolve:=", False,
                                  "ErrorValue:="		, "0.1"
                              ])
    oProject.Save()
# q3d_change_passes(design=design, name_list=name_list, passes=20)

import os

def clean_q3d_csv(file_path, remove_original=False):
    """
    清理 Q3D 导出的电容矩阵 CSV 文件：
      删除 "Capacitance Matrix" 及其前面的所有行，
      删除 "Conductance Matrix" 及其后面的所有行，
      只保留两个矩阵之间的纯数据部分。

    参数:
        file_path (str): CSV 文件的路径
        remove_original (bool): 是否删除原始文件（保留清理后的文件），
                                False 时覆盖原文件；True 时会生成 _clean 后缀的新文件。

    返回:
        str: 清理后的文件路径（若失败返回 None）
    """
    if not os.path.exists(file_path):
        print(f"文件不存在: {file_path}")
        return None

    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
    except Exception as e:
        print(f"读取文件失败: {e}")
        return None

    cap_index = None
    cond_index = None
    for i, line in enumerate(lines):
        if 'Capacitance Matrix' in line:
            cap_index = i
        elif 'Conductance Matrix' in line:
            cond_index = i
            break  # 找到导纳矩阵即停止

    if cap_index is None or cond_index is None or cap_index >= cond_index:
        print(f"警告: {file_path} 中未同时找到 'Capacitance Matrix' 和 'Conductance Matrix'，或顺序异常，跳过清理。")
        return None

    # 保留电容矩阵后一行 到 导纳矩阵前一行
    kept_lines = lines[cap_index + 1 : cond_index - 1]
    # if kept_lines and not kept_lines[-1].strip():
    #     kept_lines.pop()

    if not kept_lines:
        print(f"警告: {file_path} 清理后无数据，请检查文件格式。")
        return None

    # 确定输出文件路径
    if remove_original:
        # 生成新文件名，例如 original_clean.csv
        base, ext = os.path.splitext(file_path)
        out_path = f"{base}_clean{ext}"
    else:
        out_path = file_path  # 覆盖原文件

    try:
        with open(out_path, 'w', encoding='utf-8') as f:
            f.writelines(kept_lines)
        # print(f"清理成功: {out_path}")
        return out_path
    except Exception as e:
        print(f"写入文件失败: {e}")
        return None

def q3d_data_output(design=None, name_list=None, q3d_save_path = 'output\q3d_results'):

    # 初始化仿真
    q3d_qres = LOManalysis(design, "q3d")
    q3d = q3d_qres.sim.renderer

    # 连接q3d
    q3d.connect_ansys()

    # 获取工程中所有design
    existing_designs = q3d.pinfo.project.get_design_names()
    print(f'existing_designs = {existing_designs }')

    if name_list == None:
        name_list = existing_designs

    # 用于保存结果的列表
    result_list = []

    # 创建保存目录（相对于当前工作目录）
    # q3d_save_path = os.path.join('output', 'q3d_results')
    os.makedirs(q3d_save_path, exist_ok=True)

    # 遍历每个目标design
    for item in name_list:
        if item in existing_designs:
            # 连接到当前 item 对应的design
            q3d.connect_ansys_design(item)

            # 获取 q3d 接口对象
            oProject = q3d.pinfo.project._project
            oDesign = q3d.pinfo.design._design
            oModule = oDesign.GetModule("AnalysisSetup")

            # 构建完整的文件路径（目录 + 文件名）
            csv_path = os.path.join(q3d_save_path, f"{item}.csv")
            abs_path = os.path.abspath(csv_path)
            # print(f"导出文件: {abs_path}")

            # 注意：ExportMatrixData 可以接受正斜杠或双反斜杠路径，推荐使用正斜杠或原始字符串
            # 这里直接将 csv_path 传入即可（csv_path 是 os.path.join 的结果，在 Windows 上会使用反斜杠）
            oDesign.ExportMatrixData(
                abs_path,  # 直接传入文件路径
                "C", "", "Setup:LastAdaptive", "Original", "ohm", "nH", "fF", "mSie", 5000000000,
                "Maxwell", 0, False, 5, 8, 0
            )
            # 调用清理函数（覆盖原文件）
            clean_q3d_csv(abs_path, remove_original=False)

    # print(dir(q3d_qres))

# q3d_data_output(design=design, name_list=name_list, q3d_save_path  = 'output\q3d_results')

def q3d_matrix_g_qr_cal(ta_mat = None, ground=None, connector = None,
    qubit1_pad1 = None, qubit1_pad2 = None,  qubit1_ind=13.40,
    qubit2_pad1 = None, qubit2_pad2 = None, qubit2_ind=12.79,
    coupler_pad1 = None, coupler_pad2 = None, coupler_ind=8.79,
    f_res = 6.500,

    ):
    # 准备各结构的 pad 对列表
    pad_pairs = []
    if qubit1_pad1 is not None and qubit1_pad2 is not None:
        pad_pairs.append(((qubit1_pad1, qubit1_pad2), qubit1_ind, 'jj1', 0.0))
    if qubit2_pad1 is not None and qubit2_pad2 is not None:
        pad_pairs.append(((qubit2_pad1, qubit2_pad2), qubit2_ind, 'jj2', 0.0))
    if coupler_pad1 is not None and coupler_pad2 is not None:
        pad_pairs.append(((coupler_pad1, coupler_pad2), coupler_ind, 'jjc', 0.0))

    # 构建三个字典
    ind_dict = {}
    jj_dict = {}
    cj_dict = {}
    for pair, ind_val, jj_val, cj_val in pad_pairs:
        ind_dict[pair] = ind_val
        jj_dict[pair] = jj_val
        cj_dict[pair] = cj_val
    node_rename = {connector: 'readout_alice', ground: 'ground_main_plane'}
    opt1 = dict(
        node_rename=node_rename,
        cap_mat=ta_mat,
        ind_dict=ind_dict,
        jj_dict=jj_dict,
        cj_dict=cj_dict,
    )
    # print(f'opt1={opt1}')
    cell_1 = Cell(opt1)

    # subsystem 1: transmon Alice
    transmon_alice = Subsystem(name='transmon_alice', sys_type='TRANSMON', nodes=['jj1'])
    # transmon_alice = Subsystem(name='transmon_alice', sys_type='TRANSMON', nodes=['jj2'])


    # subsystem 2: Alice readout resonator
    q_opts = dict(
        f_res = f_res, # resonator dressed frequency in GHz
        Z0 = 50, # characteristic impedance in Ohm
        vp = 0.404314 * c_light # phase velocity
    )
    res_alice = Subsystem(name='readout_alice', sys_type='TL_RESONATOR', nodes=['readout_alice'], q_opts=q_opts)

    composite_sys = CompositeSystem(
        subsystems=[transmon_alice,  res_alice,],
        cells=[cell_1],
        grd_node='ground_main_plane',
        nodes_force_keep=['readout_alice']
    )

    cg = composite_sys.circuitGraph()
    print(cg)

    hilbertspace = composite_sys.create_hilbertspace()
    print(hilbertspace)
    hilbertspace = composite_sys.add_interaction()

    hamiltonian_results = composite_sys.hamiltonian_results(hilbertspace, evals_count=30)
    hamiltonian_results['chi_in_MHz'].to_dataframe()

    f1 = hamiltonian_results['fQ_in_Ghz']['transmon_alice']*1e9
    f2 = hamiltonian_results['fQ_in_Ghz']['readout_alice']*1e9
    print(f'比特1频率为：f1 = {f1*1e-9} GHz.')
    print(f'谐振腔1频率为：f2 = {f2*1e-9} GHz.')
    C = 1/(8*f2*50)
    print(f'谐振腔等效电容为：C = {C*1e15}fF.')
    g = -cg.C_k[0][1]*math.sqrt(f1*f2/(cg.C_k[0][0]*C*1e15))/2*1e-6
    print(f"比特与谐振腔之间的等效耦合强度为：g = {g}MHz.")

    print('比特1 等效电容：', cg.C_k[0][0], 'fF.')
    print('比特1-谐振腔1 耦合电容：', abs(cg.C_k[0][1]), 'fF.')
    print('比特1 非谐性：', hilbertspace[0].EC , 'MHz.')

    result1 = f1*1e-9, f2*1e-9, cg.C_k[0][0], abs(cg.C_k[0][1]), -hilbertspace[0].EC, g
    if len(cg.C_k) >= 3:
        print('耦合器 等效电容：', cg.C_k[2][2], 'fF.')
        print('耦合器 非谐性：', hilbertspace[1].EC , 'MHz.')
    return result1

    # return f1, f2, C, g, cg
# f1, f2, C, g, cg = cal_g_qr(ta_mat = ta_mat)

def q3d_matrix_alpha_cal(ta_mat = None, ground=None, connector = None,
    qubit1_pad1 = None, qubit1_pad2 = None,  qubit1_ind=13.40,
    qubit2_pad1 = None, qubit2_pad2 = None, qubit2_ind=12.79,
    coupler_pad1 = None, coupler_pad2 = None, coupler_ind=8.79,
    f_res = 6.500,
    ):
    # 准备各结构的 pad 对列表
    pad_pairs = []
    if qubit1_pad1 is not None and qubit1_pad2 is not None:
        pad_pairs.append(((qubit1_pad1, qubit1_pad2), qubit1_ind, 'jj1', 0.0))
    if qubit2_pad1 is not None and qubit2_pad2 is not None:
        pad_pairs.append(((qubit2_pad1, qubit2_pad2), qubit2_ind, 'jj2', 0.0))
    if coupler_pad1 is not None and coupler_pad2 is not None:
        pad_pairs.append(((coupler_pad1, coupler_pad2), coupler_ind, 'jjc', 0.0))

    # 构建三个字典
    ind_dict = {}
    jj_dict = {}
    cj_dict = {}
    for pair, ind_val, jj_val, cj_val in pad_pairs:
        ind_dict[pair] = ind_val
        jj_dict[pair] = jj_val
        cj_dict[pair] = cj_val
    node_rename = {connector: 'readout_alice', ground: 'ground_main_plane'}
    opt1 = dict(
        node_rename=node_rename,
        cap_mat=ta_mat,
        ind_dict=ind_dict,
        jj_dict=jj_dict,
        cj_dict=cj_dict,
    )
    # print(f'opt1={opt1}')
    cell_1 = Cell(opt1)

    # subsystem 1: transmon Alice
    q_opts = dict(
        # flux=1,
        # d = 0.5,
        ng=0,
        ncut = 10,
        truncated_dim = 4)
    transmon_alice = Subsystem(name='transmon_alice', sys_type='TRANSMON', nodes=['jj1'],q_opts=q_opts)

    # subsystem 2: transmon Bob
    q_opts_bob = dict(
        flux=0,
        d = 0,
        ng=0,
        ncut = 10,
        truncated_dim = 4)
    transmon_bob = Subsystem(name='transmon_bob', sys_type='TunableTRANSMON', nodes=['jjc'],q_opts=q_opts_bob)
    # subsystem 2: transmon Charlie
    transmon_charlie = Subsystem(name='transmon_charlie', sys_type='TRANSMON', nodes=['jj2'],q_opts=q_opts)


    composite_sys = CompositeSystem(
        subsystems=[transmon_alice, transmon_bob,transmon_charlie],
        cells=[cell_1],
        grd_node='ground_main_plane',
        # nodes_force_keep=['readout_alice']
    )

    cg = composite_sys.circuitGraph()
    hilbertspace = composite_sys.create_hilbertspace()
    print(cg,hilbertspace)

    hilbertspace = composite_sys.add_interaction()
    hilbertspace.hamiltonian()

    hamiltonian_results = composite_sys.hamiltonian_results(hilbertspace, evals_count=30)
    hamiltonian_results['chi_in_MHz'].to_dataframe()
    f_a = round(hamiltonian_results['fQ_in_Ghz']['transmon_alice'],2)
    f_c= round(hamiltonian_results['fQ_in_Ghz']['transmon_bob'],2)
    f_b = round(hamiltonian_results['fQ_in_Ghz']['transmon_charlie'],2)

    print('耦合器 频率：', hamiltonian_results['fQ_in_Ghz']['transmon_bob'], 'GHz.')
    print('耦合器 等效电容：', cg.C_k[1][1], 'fF.')
    print('耦合器 非谐性：', hilbertspace[1].EC,'MHz.')

    print('比特2 非谐性：', hilbertspace[2].EC, 'MHz.')

    result2 = hamiltonian_results['fQ_in_Ghz']['transmon_bob'], cg.C_k[1][1], -hilbertspace[1].EC
    return result2

    # return cell_1, transmon_alice, transmon_bob, transmon_charlie, hilbertspace, cg, hamiltonian_results
# cell_1, transmon_alice, transmon_bob, transmon_charlie, hilbertspace, cg, hamiltonian_results  = calc_alpha()

import pandas as pd

def q3d_matrix_cal(params, name, calc_g_qr=True, calc_alpha=True):
    """
    参数：
        params : dict - 计算所需的参数字典
        name : str - 表格第一列的名称（若为 None 或空则不添加）
        calc_g_qr : bool - 是否计算比特-腔耦合部分
        calc_alpha : bool - 是否计算腔的非谐性部分
    返回：
        pd.DataFrame - 根据实际计算内容动态构建的表格
    """
    rows = []          # 存储每一行的数据字典
    row_names = []     # 存储每一行的名称（用于插入第一列）

    # 1. 计算比特-腔耦合部分（如果启用）
    if calc_g_qr:
        fq1, fr1, Cq, Cqr, alpha_q1, g_qr = q3d_matrix_g_qr_cal(**params)
        rows.append({
            '比特频率': fq1,
            '谐振腔设计频率': fr1,
            '比特等效电容': Cq,
            '比特与腔的等效耦合电容': Cqr,
            '非谐性': alpha_q1,
            '比特与腔的耦合强度': g_qr,
        })
        row_names.append('比特')

    # 2. 计算腔的非谐性部分（如果启用）
    if calc_alpha:
        fc, Cc, alpha_c = q3d_matrix_alpha_cal(**params)
        rows.append({
            '比特频率': fc,
            '谐振腔设计频率': None,      # 腔没有谐振腔设计频率
            '比特等效电容': Cc,
            '比特与腔的等效耦合电容': None,
            '非谐性': alpha_c,
            '比特与腔的耦合强度': None,
        })
        row_names.append('腔')

    # 如果两个都没计算，返回空 DataFrame（或仅含名称的表头）
    if not rows:
        df = pd.DataFrame()
        if name:
            df.insert(0, '名称', [])
        return df

    # 构建 DataFrame，行顺序与 rows 一致
    df = pd.DataFrame(rows)
    if name:
        df.insert(0, '名称', row_names)   # 第一列用对应的行名

    display(df)
    return df


def parse_number_list(data_str: str) -> list[float]:
    """
    将多行数字文本解析为浮点数列表。
    自动忽略空行和前后空白。
    """

    numbers = [float(line.strip())
               for line in data_str.strip().splitlines()]
    print(numbers)
    data = pd.DataFrame({
        '序号': list(range(1, len(numbers) + 1)),
        '数值': numbers,
    })
    display(data)


def coupling_q_predict(coupling_lengths, q_values, target_q_values, degree=2, method='exponential',
                       name_x='耦合长度 (um)', name_y='品质因数 Q',
                       title='Q1_Coupling_',
                       save_fig=True,
                       fig_name=None):
    """
    拟合 耦合长度 (coupling_length) 与 Q 值 (Quality Factor) 的关系，并根据目标 Q 值逆向预测所需的耦合长度。
    """
    coupling_lengths = np.asarray(coupling_lengths, dtype=float)
    q_values = np.asarray(q_values, dtype=float)
    target_q_values = np.asarray(target_q_values, dtype=float)

    # ---------- 1. 拟合与逆向反演部分 ----------
    if method == 'exponential':
        # Q 值通常随耦合长度呈指数衰减/变化: Q(L) = a * exp(-b * L) + c
        def exp_func(x, a, b, c):
            return a * np.exp(-b * x) + c

        p0 = [max(q_values) - min(q_values), 0.005, min(q_values)]
        try:
            popt, _ = curve_fit(exp_func, coupling_lengths, q_values, p0=p0, maxfev=10000)
            fit_func = lambda x: exp_func(x, *popt)
            # 已知 Q 反推 L: L = -ln((Q - c) / a) / b
            inv_func = lambda q: -np.log(np.maximum((q - popt[2]) / popt[0], 1e-9)) / popt[1]
        except Exception as e:
            print(f"指数拟合收敛失败 ({e})，将自动切换为多项式拟合。")
            method = 'polynomial'

    if method == 'polynomial':
        from numpy.polynomial import Polynomial
        poly_fit = Polynomial.fit(coupling_lengths, q_values, degree)
        fit_func = lambda x: poly_fit(x)

        def inv_func(q_target):
            results = []
            for q in q_target:
                p_temp = poly_fit - q
                roots = p_temp.roots()
                real_roots = [r.real for r in roots if
                              np.isreal(r) and min(coupling_lengths) * 0.5 <= r.real <= max(coupling_lengths) * 1.5]
                results.append(real_roots[0] if real_roots else np.nan)
            return np.array(results)

    x_smooth = np.linspace(min(coupling_lengths), max(coupling_lengths), 200)
    y_smooth = fit_func(x_smooth)
    predicted_lengths = inv_func(target_q_values)

    # ---------- 2. 绘图 ----------
    plt.figure(figsize=(10, 6))
    plt.scatter(coupling_lengths, q_values, color='red', label='仿真实际数据', s=60, zorder=4)
    plt.plot(x_smooth, y_smooth, color='blue', label=f'{method} 拟合曲线', linewidth=2)
    plt.scatter(target_lengths_placeholder := predicted_lengths, target_q_values, color='green', label='目标预测点',
                s=100, marker='*', zorder=5)

    plt.title(f'{title}{name_x}与{name_y}的关系拟合', fontsize=14)
    plt.xlabel(name_x, fontsize=12)
    plt.ylabel(name_y, fontsize=12)
    plt.legend(fontsize=10)

    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    plt.grid(True)

    # ---------- 3. 保存图像与结果 CSV ----------
    if save_fig:
        save_dir = os.path.join('data', 'subfolder')
        os.makedirs(save_dir, exist_ok=True)
        if fig_name is None:
            fig_name = f'{title}coupling_vs_Q_fit'
        fig_path = os.path.join(save_dir, f'{fig_name}.png')
        plt.savefig(fig_path, dpi=300, bbox_inches='tight')
        print(f"拟合图形已保存至：{fig_path}")

    plt.show()

    print(f'目标{name_y}为：{target_q_values.tolist()}。')
    print(f'预测对应的{name_x}为：{np.round(predicted_lengths, 3).tolist()}。')

    df = pd.DataFrame({
        name_y: target_q_values,
        name_x: np.round(predicted_lengths, 3)
    })

    save_dir = os.path.join('data', 'subfolder')
    os.makedirs(save_dir, exist_ok=True)
    csv_path = os.path.join(save_dir, f'{title}target_Q_prediction.csv')
    df.to_csv(csv_path, index=False, encoding='utf-8-sig')

    display(df)
    return predicted_lengths