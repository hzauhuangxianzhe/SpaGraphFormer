from turtle import right
import scanpy as sc
import matplotlib.pyplot as plt
import numpy as np
import os
from datetime import datetime
import scipy.sparse as sp
from matplotlib.colors import LinearSegmentedColormap
import pathlib
from typing import Optional, Union, List, Tuple, Any

# 颜色映射函数
def blue_to_pink_cmap():
    """创建基础蓝色到粉色渐变的颜色映射"""
    colors = [(0, 'blue'), (1, 'pink')]  # 位置, 颜色对
    return LinearSegmentedColormap.from_list('blue_pink', colors)

def blue_to_pink_precise_cmap():
    """创建使用精确RGB值的蓝色到粉色渐变颜色映射"""
    royal_blue = (65/255, 105/255, 225/255)  # 皇家蓝
    light_pink = (255/255, 182/255, 193/255)  # 浅粉色
    return LinearSegmentedColormap.from_list('blue_pink_precise', [royal_blue, light_pink])

def blue_to_pink_multi_cmap():
    """创建多阶段渐变的颜色映射：深蓝 -> 蓝色 -> 浅蓝 -> 浅粉 -> 粉色"""
    colors = [
        (0.00, (25/255, 25/255, 112/255)),  # 午夜蓝
        (0.25, (65/255, 105/255, 225/255)),  # 皇家蓝
        (0.50, (173/255, 216/255, 230/255)),  # 浅蓝
        (0.75, (255/255, 182/255, 193/255)),  # 浅粉
        (1.00, (219/255, 112/255, 147/255))   # 中粉
    ]
    return LinearSegmentedColormap.from_list('blue_pink_multi', colors)

# 创建自定义颜色映射函数
def create_custom_cmap(colors, name='custom_cmap'):
    """
    创建自定义颜色映射
    
    参数:
    colors: 颜色列表，可以是颜色名称字符串、RGB元组或十六进制代码
    name: 颜色映射名称
    
    返回:
    自定义颜色映射对象
    """
    return LinearSegmentedColormap.from_list(name, colors)

def plot_gene_spatial(
    adata, 
    gene_name, 
    use_layer=None,  # 'log1p', 'counts' 或 None (使用adata.X)
    vmin_ratio=0,
    vmax_ratio=1,
    spot_size=300,
    cmap='magma',
    # 新增 - 自定义渐变颜色参数
    custom_colors=None,  # 自定义颜色列表，例如['blue', 'white', 'red']
    # 文件保存相关参数
    output_folder="./marker_gene_view_results",
    file_prefix="",  # 文件名前缀
    file_suffix="",  # 文件名后缀
    file_format="png",  # 文件格式
    include_timestamp=True,  # 是否在文件名中包含时间戳
    include_params=True,  # 是否在文件名中包含参数信息
    custom_filename=None,  # 完全自定义的文件名（如果提供，将忽略其他文件名参数）
    # 其他可视化参数
    figsize=(8, 8),
    dpi=300,
    show=True,  # 是否显示图像
    save=True,   # 是否保存图像
    ax=None,     # 添加ax参数，允许在指定的坐标轴上绘图
    # 新增参数 - 更灵活的可视化控制
    show_title=True,    # 是否显示标题
    custom_title=None,  # 自定义标题文本，如果提供则使用此标题
    title_fontsize=12,  # 标题字体大小
    title_color='black', # 标题颜色
    frameon=False,      # 是否显示框架
    legend_loc=None,   # 图例位置
    colorbar_loc=None,  # 颜色条位置
    img_key=None,       # 图像键名
    alpha_img=1,        # 图像透明度
    return_fig=False,   # 是否返回fig对象
    bbox_inches='tight' # 保存图像时的边界框设置
):
    """
    使用不同的数据源(log1p或adata.X)绘制marker基因的空间表达图
    
    参数:
    adata: AnnData对象
    gene_name: 要可视化的基因名
    use_layer: 使用的数据层，可选'log1p'、'counts'或None(使用adata.X)
    vmin_ratio: 表达值最小值的比例(相对于最大表达值)
    vmax_ratio: 表达值最大值的比例(相对于最大表达值)
    spot_size: 空间点的大小
    cmap: 颜色映射
    custom_colors: 自定义渐变颜色列表，如果提供，将创建自定义颜色映射
    
    文件保存相关参数:
    output_folder: 输出文件夹路径
    file_prefix: 文件名前缀
    file_suffix: 文件名后缀
    file_format: 文件格式（不含点，如"png", "pdf", "svg"）
    include_timestamp: 是否在文件名中包含时间戳
    include_params: 是否在文件名中包含参数信息
    custom_filename: 完全自定义的文件名（若提供，将忽略其他文件名参数）
    
    其他参数:
    figsize: 图像大小
    dpi: 图像分辨率
    show: 是否显示图像
    save: 是否保存图像
    ax: matplotlib轴对象，如果为None则创建新的
    
    新增可视化控制参数:
    show_title: 是否显示标题
    custom_title: 自定义标题文本，如果提供则使用此标题
    title_fontsize: 标题字体大小
    title_color: 标题颜色
    frameon: 是否显示框架
    legend_loc: 图例位置
    colorbar_loc: 颜色条位置
    img_key: 图像键名
    alpha_img: 图像透明度
    return_fig: 是否返回fig对象
    bbox_inches: 保存图像时的边界框设置
    
    返回:
    fig: matplotlib图形对象
    ax: matplotlib轴对象
    output_path: 保存的图像路径(如果save=True)
    """
    # 确保输出文件夹存在(即使不保存图像，也确保文件夹存在)
    if output_folder:
        pathlib.Path(output_folder).mkdir(parents=True, exist_ok=True)
    
    # 检查是否使用自定义颜色
    if custom_colors is not None:
        cmap = create_custom_cmap(custom_colors, name=f'custom_{gene_name}')
    
    # 确保基因在数据中存在
    if gene_name not in adata.var_names:
        raise ValueError(f"基因 {gene_name} 不在数据集中")
    
    # 获取基因索引
    gene_idx = adata.var_names.get_loc(gene_name)
    
    # 根据选择的数据源获取表达值
    if use_layer is not None:
        if use_layer not in adata.layers:
            raise ValueError(f"数据层 {use_layer} 不存在，可选层: {list(adata.layers.keys())}")
        
        # 从指定层获取基因表达数据
        expr_data = adata.layers[use_layer][:, gene_idx]
    else:
        # 使用adata.X数据
        expr_data = adata.X[:, gene_idx]
    
    # 处理稀疏矩阵
    if sp.issparse(expr_data):
        expr_data = expr_data.toarray().flatten()
    elif isinstance(expr_data, np.matrix):
        expr_data = np.array(expr_data).flatten()
    elif isinstance(expr_data, np.ndarray) and expr_data.ndim > 1:
        # 处理多维数组情况
        expr_data = expr_data.flatten()
    
    # 防止空数据或全为零的数据，这会导致后续vmin/vmax计算出错
    if len(expr_data) == 0 or np.max(expr_data) == 0:
        raise ValueError(f"基因 {gene_name} 的表达数据为空或全为零")
    
    # 计算最大表达值用于设置vmin和vmax
    max_expression = np.max(expr_data)
    
    # 计算vmin和vmax的具体值
    vmin = max_expression * vmin_ratio
    vmax = max_expression * vmax_ratio
    
    # 生成输出路径(如果需要保存)
    output_path = None
    if save:
        # 生成文件名
        if custom_filename:
            # 使用自定义文件名
            output_file_name = f"{custom_filename}.{file_format}"
        else:
            # 构建文件名组件
            components = []
            
            # 添加前缀(如果有)
            if file_prefix:
                components.append(file_prefix)
            
            # 添加基因名称
            components.append(gene_name)
            
            # 添加数据源
            data_source = use_layer if use_layer else "X"
            components.append(data_source)
            
            # 添加参数信息(如果需要)
            if include_params:
                components.append(f"vmin{vmin_ratio}_vmax{vmax_ratio}")
                components.append(f"size{spot_size}")
                
                # 如果使用自定义cmap，添加到文件名
                if isinstance(cmap, str):
                    components.append(cmap)
                elif custom_colors is not None:
                    components.append("custom_cmap")
            
            # 添加时间戳(如果需要)
            if include_timestamp:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                components.append(timestamp)
            
            # 添加后缀(如果有)
            if file_suffix:
                components.append(file_suffix)
            
            # 组合文件名
            output_file_name = "_".join(components) + f".{file_format}"
        
        # 完整输出路径
        output_path = os.path.join(output_folder, output_file_name)
    
    # 如果没有提供ax，则创建新的图形和轴
    fig = None
    if ax is None:
        if return_fig:
            # 使用scanpy的方式创建图形
            fig = sc.pl.spatial(
                adata,
                color=[gene_name],
                spot_size=spot_size,
                img_key=img_key,
                alpha_img=alpha_img,
                cmap=cmap,
                vmin=vmin,
                vmax=vmax,
                layer=use_layer,
                frameon=frameon,
                legend_loc=legend_loc,
                colorbar_loc=colorbar_loc,
                title=custom_title if custom_title is not None else "",
                show=False,
                return_fig=True
            )
            ax = fig.axes[0]  # 获取第一个轴
        else:
            # 创建常规matplotlib图形
            fig, ax = plt.subplots(figsize=figsize)
    
    # 如果不是使用return_fig方式，则使用传统方式绘图
    if not return_fig or ax is not None:
        try:
            sc.pl.spatial(
                adata,
                color=[gene_name],
                spot_size=spot_size,
                img_key=img_key,
                alpha_img=alpha_img,
                cmap=cmap,
                vmin=vmin,
                vmax=vmax,
                layer=use_layer,
                ax=ax,
                frameon=frameon,
                legend_loc=legend_loc,
                colorbar_loc=colorbar_loc,
                title="" if custom_title is not None else None,  # 如果有自定义标题，先设为空
                show=False
            )
            
            # 如果需要自定义标题
            if custom_title is not None:
                ax.set_title(custom_title, fontsize=title_fontsize, color=title_color)
        except Exception as e:
            print(f"绘图出错: {str(e)}")
            raise
    
    # 添加vmin和vmax比例注释
    if show_title and custom_title is None:
        data_source = use_layer if use_layer else "X"
        ax.text(
            0.5, 1.05,
            f"{data_source}: {gene_name}, vmin={vmin_ratio*100:.0f}%, vmax={vmax_ratio*100:.0f}%",
            transform=ax.transAxes,
            ha='center', va='center',
            fontsize=title_fontsize, color=title_color,
            bbox=dict(facecolor='white', alpha=0.8, edgecolor='none')
        )
    
    # 打印表达信息
    data_source = use_layer if use_layer else "X"
    print(f"数据源: {data_source}, 基因: {gene_name}")
    print(f"vmin比例={vmin_ratio}({vmin:.4f}), vmax比例={vmax_ratio}({vmax:.4f})")
    print(f"表达值范围: {np.min(expr_data):.4f} - {np.max(expr_data):.4f}")
    
    # 保存图像(如果需要)
    if save and output_path:
        try:
            if return_fig and fig is not None:
                # 设置图形大小
                fig.set_size_inches(*figsize)
                # 保存图形
                fig.savefig(output_path, dpi=dpi, format=file_format, bbox_inches=bbox_inches)
            elif fig is not None:
                # 常规matplotlib保存
                plt.savefig(output_path, dpi=dpi, format=file_format, bbox_inches=bbox_inches)
            print(f"图像已保存至 {output_path}")
        except Exception as e:
            print(f"保存图像出错: {str(e)}")
    
    # 控制是否显示图像
    if show:
        if fig is not None and not return_fig:
            plt.tight_layout()
        plt.show()
    
    return fig, ax, output_path  # 返回图形对象、轴对象和保存路径

def plot_gene_comparison(
    adata, 
    gene_name, 
    vmin_ratio=0, 
    vmax_ratio=1, 
    spot_size=300, 
    cmap='magma', 
    use_cmap=None,
    # 新增 - 自定义渐变颜色参数
    custom_colors=None,  # 自定义颜色列表
    # 文件保存相关参数
    output_folder=None,  # 修改为可选参数，但在保存图像时会检查
    file_prefix="comparison",  # 文件名前缀
    file_suffix="",  # 文件名后缀
    file_format="png",  # 文件格式
    include_timestamp=True,  # 是否在文件名中包含时间戳
    include_params=True,  # 是否在文件名中包含参数信息
    custom_filename=None,  # 完全自定义的文件名
    # 其他参数
    dpi=300,
    save=True, 
    show=True,
    # 新增 - 图像大小参数
    figsize=(16, 8)
):
    """同时可视化基因在log1p和原始数据中的表达
    
    参数:
    adata: AnnData对象
    gene_name: 要可视化的基因名
    vmin_ratio/vmax_ratio: 表达值最小值/最大值的比例
    spot_size: 空间点的大小
    cmap: 颜色映射名称（如'viridis', 'magma'等）
    use_cmap: 使用预定义的蓝粉色渐变（'blue_to_pink', 'blue_to_pink_precise', 'blue_to_pink_multi'）
    custom_colors: 自定义渐变颜色列表，如['blue', 'green', 'red']
    
    文件保存相关参数:
    output_folder: 输出文件夹路径（如果save=True则必需）
    file_prefix: 文件名前缀
    file_suffix: 文件名后缀
    file_format: 文件格式（不含点，如"png", "pdf", "svg"）
    include_timestamp: 是否在文件名中包含时间戳
    include_params: 是否在文件名中包含参数信息
    custom_filename: 完全自定义的文件名
    
    其他参数:
    dpi: 图像分辨率
    save: 是否保存图像
    show: 是否显示图像
    figsize: 图像大小，默认(16, 8)
    
    返回:
    fig: matplotlib图形对象
    axes: matplotlib轴对象列表
    """
    # 检查需要保存但没有提供输出文件夹的情况
    if save and output_folder is None:
        raise ValueError("如果save=True，必须提供output_folder参数")
    
    # 如果提供了输出文件夹，确保它存在
    if output_folder:
        pathlib.Path(output_folder).mkdir(parents=True, exist_ok=True)
    
    # 检查是否使用自定义颜色
    if custom_colors is not None:
        cmap = create_custom_cmap(custom_colors, name=f'custom_{gene_name}')
    # 或者使用预定义的颜色映射
    elif use_cmap == 'blue_to_pink':
        cmap = blue_to_pink_cmap()
    elif use_cmap == 'blue_to_pink_precise':
        cmap = blue_to_pink_precise_cmap()
    elif use_cmap == 'blue_to_pink_multi':
        cmap = blue_to_pink_multi_cmap()
    
    # 确保基因在数据中存在
    if gene_name not in adata.var_names:
        raise ValueError(f"基因 {gene_name} 不在数据集中")
    
    # 检查log1p数据层是否存在
    if "log1p" not in adata.layers:
        raise ValueError("log1p数据层不存在，请先使用 sc.pp.log1p(adata) 进行处理")
    
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    try:
        # 绘制log1p数据
        _, _, _ = plot_gene_spatial(
            adata, 
            gene_name, 
            use_layer="log1p", 
            vmin_ratio=vmin_ratio, 
            vmax_ratio=vmax_ratio,
            spot_size=spot_size,
            cmap=cmap,
            custom_colors=custom_colors,  # 传递自定义颜色
            output_folder=output_folder if save else None,  # 只有在需要保存时才传递输出文件夹
            save=False,  # 不单独保存子图
            show=False,  # 不单独显示
            ax=axes[0]  # 使用子图的第一个轴
        )
        axes[0].set_title(f"{gene_name} (log1p data)")
        
        # 绘制原始数据(X)
        _, _, _ = plot_gene_spatial(
            adata, 
            gene_name, 
            use_layer=None,  # 使用X矩阵 
            vmin_ratio=vmin_ratio, 
            vmax_ratio=vmax_ratio,
            spot_size=spot_size,
            cmap=cmap,
            custom_colors=custom_colors,  # 传递自定义颜色
            output_folder=output_folder if save else None,  # 只有在需要保存时才传递输出文件夹
            save=False,  # 不单独保存子图
            show=False,  # 不单独显示
            ax=axes[1]  # 使用子图的第二个轴
        )
        axes[1].set_title(f"{gene_name} (spatial_reconstruction)")
    except Exception as e:
        print(f"绘制比较图出错: {str(e)}")
        plt.close(fig)  # 关闭图形以防止显示不完整的图
        raise
    
    plt.tight_layout()
    
    # 保存整个比较图
    if save:
        # 生成文件名
        if custom_filename:
            # 使用自定义文件名
            output_file_name = f"{custom_filename}.{file_format}"
        else:
            # 构建文件名组件
            components = []
            
            # 添加前缀(如果有)
            if file_prefix:
                components.append(file_prefix)
            
            # 添加基因名称
            components.append(gene_name)
            
            # 添加参数信息(如果需要)
            if include_params:
                components.append(f"vmin{vmin_ratio}_vmax{vmax_ratio}")
                components.append(f"size{spot_size}")
                
                # 添加颜色映射信息
                if custom_colors is not None:
                    components.append("custom_cmap")
                elif use_cmap:
                    components.append(use_cmap)
                elif isinstance(cmap, str):
                    components.append(cmap)
                else:
                    components.append("custom_cmap")
            
            # 添加时间戳(如果需要)
            if include_timestamp:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                components.append(timestamp)
            
            # 添加后缀(如果有)
            if file_suffix:
                components.append(file_suffix)
            
            # 组合文件名
            output_file_name = "_".join(components) + f".{file_format}"
        
        # 完整输出路径
        output_path = os.path.join(output_folder, output_file_name)
        
        # 保存图像
        try:
            plt.savefig(output_path, dpi=dpi, format=file_format, bbox_inches='tight')
            print(f"比较图已保存至 {output_path}")
        except Exception as e:
            print(f"保存比较图出错: {str(e)}")
    
    if show:
        plt.show()
    
    return fig, axes