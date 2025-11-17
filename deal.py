#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, sys, time, signal
import json, math, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from numpy.fft import fft2, fftshift, ifft2, ifftshift
from skimage import io, transform, color, filters, feature
import traceback

# ====== 字体配置修复 ======
import matplotlib.font_manager as fm

def setup_chinese_font():
    """设置中文字体，解决Glyph缺失问题"""
    plt.rcParams.update(plt.rcParamsDefault)
    
    chinese_fonts = [
        'SimHei', 
        'Microsoft YaHei', 
        'KaiTi', 
        'SimSun', 
        'NSimSun', 
        'FangSong',
        'DejaVu Sans',
        'Arial'
    ]
    
    available_fonts = [f.name for f in fm.fontManager.ttflist]
    
    selected_font = None
    for font in chinese_fonts:
        if any(font in f for f in available_fonts):
            selected_font = font
            break
    
    if selected_font:
        print(f"✅ 使用字体: {selected_font}")
        plt.rcParams.update({
            'font.family': 'sans-serif',
            'font.sans-serif': [selected_font, 'DejaVu Sans', 'Arial'],
            'font.size': 12,
            'axes.titlesize': 14,
            'axes.labelsize': 12,
            'xtick.labelsize': 10,
            'ytick.labelsize': 10,
            'legend.fontsize': 10,
            'figure.dpi': 100,
            'savefig.dpi': 300,
        })
    else:
        print("⚠️  未找到中文字体，使用默认字体")
        plt.rcParams.update({
            'font.family': 'sans-serif',
            'font.size': 12,
            'axes.titlesize': 14,
            'axes.labelsize': 12,
            'figure.dpi': 100,
            'savefig.dpi': 300,
        })

setup_chinese_font()

# ====== 配置 ======
os.environ.update({
    "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", 
    "OPENBLAS_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1",
    "KMP_DUPLICATE_LIB_OK": "TRUE", "MPLBACKEND": "Agg"
})

INPUT_DIR = r"D:\aim\length-deal\Data\cutting"
CALIB_JSON = r"D:\aim\length-deal\calibration_result.json"
OUTPUT_DIR = r"D:\aim\length-deal\fft_fiber_direction_output"

TILE_PX = 192
STRIDE_PX = 32
MAX_IMAGES = 2

def log(msg): print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

def ensure_dir(p): Path(p).mkdir(parents=True, exist_ok=True)

# ====== FFT核心功能 ======
def fft_analysis(gray_image):
    """FFT分析：返回对数幅度谱和频域数据"""
    try:
        data = gray_image.astype(np.float32)
        F = fft2(data)
        F_shifted = fftshift(F)
        magnitude = np.abs(F_shifted)
        magnitude[magnitude == 0] = 1e-9
        log_magnitude = np.log(magnitude)
        return log_magnitude, F_shifted
    except Exception as e:
        log(f"[FFT ERROR] {e}")
        return None, None

def find_spectral_peaks(mag_log, num_peaks=4, exclusion_radius=15):
    """频谱峰值检测"""
    try:
        H, W = mag_log.shape
        center_y, center_x = H//2, W//2
        y, x = np.ogrid[:H, :W]
        mask = (y - center_y)**2 + (x - center_x)**2 > exclusion_radius**2
        mag_masked = mag_log.copy()
        mag_masked[~mask] = np.min(mag_log)
        coordinates = feature.peak_local_max(
            mag_masked, min_distance=10, threshold_rel=0.3, num_peaks=num_peaks
        )
        return coordinates.tolist()
    except Exception as e:
        log(f"[PEAK ERROR] {e}")
        return []

def notch_filter(gray_image, num_peaks=4, radius=8):
    """陷波滤波器"""
    try:
        mag_log, F_shifted = fft_analysis(gray_image)
        if mag_log is None: return gray_image, 0
        H, W = gray_image.shape
        peaks = find_spectral_peaks(mag_log, num_peaks, radius+5)
        if not peaks: return gray_image, 0
        y, x = np.ogrid[:H, :W]
        filter_mask = np.ones_like(F_shifted, dtype=np.complex64)
        for py, px in peaks:
            distance = (y - py)**2 + (x - px)**2
            sym_y, sym_x = H-1-py, W-1-px
            distance_sym = (y - sym_y)**2 + (x - sym_x)**2
            filter_mask[distance <= radius**2] = 0.0
            filter_mask[distance_sym <= radius**2] = 0.0
        filtered_freq = F_shifted * filter_mask
        filtered_image = np.real(ifft2(ifftshift(filtered_freq)))
        filtered_image = filtered_image - np.min(filtered_image)
        if np.max(filtered_image) > 0: filtered_image = filtered_image / np.max(filtered_image)
        return (filtered_image * 255).astype(np.uint8), len(peaks)
    except Exception as e:
        log(f"[NOTCH ERROR] {e}")
        return gray_image, 0

def estimate_rotation_angle(gray_image):
    """旋转角度估计"""
    try:
        mag_log, _ = fft_analysis(gray_image)
        if mag_log is None: return 0.0
        H, W = mag_log.shape
        radius = min(H, W) // 2 - 5
        if radius < 20: return 0.0
        polar = transform.warp_polar(mag_log, radius=radius, output_shape=(radius, 180), scaling='linear')
        energy_by_angle = np.sum(polar, axis=0)
        if len(energy_by_angle) == 0: return 0.0
        best_angle_idx = np.argmax(energy_by_angle)
        best_angle = float(best_angle_idx * 2.0)
        actual_angle = -(best_angle - 90.0) if best_angle > 90 else best_angle
        return actual_angle
    except Exception as e:
        log(f"[ROTATION ERROR] {e}")
        return 0.0

def analyze_texture_orientation(patch):
    """纹理方向分析"""
    try:
        if patch.shape != (TILE_PX, TILE_PX): return np.nan, np.nan, 0.0
        mag_log, _ = fft_analysis(patch)
        if mag_log is None: return np.nan, np.nan, 0.0
        H, W = mag_log.shape
        radius = min(H, W) // 2 - 2
        if radius < 10: return np.nan, np.nan, 0.0
        polar = transform.warp_polar(mag_log, radius=radius, output_shape=(radius, 180), scaling='linear')
        energy = np.sum(polar, axis=0)
        if len(energy) < 2: return np.nan, np.nan, 0.0
        top2_indices = np.argsort(energy)[-2:]
        angle1, angle2 = top2_indices * (180.0 / len(energy))
        energy1, energy2 = energy[top2_indices[1]], energy[top2_indices[0]]
        significance = (energy1 - energy2) / (energy1 + 1e-9) if energy1 > 0 else 0.0
        return float(angle1 % 180.0), float(angle2 % 180.0), float(significance)
    except Exception as e:
        log(f"[TEXTURE ERROR] {e}")
        return np.nan, np.nan, 0.0

def plot_fft_spectrum_with_directions(mag_log, angle1, angle2, output_path, title_suffix=""):
    """绘制带纤维方向标注的FFT频谱图"""
    try:
        fig, ax = plt.subplots(figsize=(8, 6))
        
        # 显示FFT幅度谱
        im = ax.imshow(mag_log, cmap='hot', aspect='auto')
        ax.set_title(f'FFT频谱图 - 纤维主方向标注{title_suffix}', fontsize=14)
        ax.set_xlabel('频率X')
        ax.set_ylabel('频率Y')
        
        # 添加颜色条
        cbar = plt.colorbar(im, ax=ax, shrink=0.8)
        cbar.set_label('对数幅度', rotation=270, labelpad=15)
        
        H, W = mag_log.shape
        cy, cx = H // 2, W // 2
        r = min(H, W) // 3  # 方向线长度
        
        # 标注纤维主方向
        if np.isfinite(angle1) and np.isfinite(angle2):
            # 将角度转换为弧度
            ang1_rad = np.deg2rad(angle1)
            ang2_rad = np.deg2rad(angle2)
            
            # 计算方向线终点
            end_x1 = cx + r * np.cos(ang1_rad)
            end_y1 = cy + r * np.sin(ang1_rad)
            end_x2 = cx + r * np.cos(ang2_rad)
            end_y2 = cy + r * np.sin(ang2_rad)
            
            # 绘制方向线
            ax.plot([cx, end_x1], [cy, end_y1], 'b-', linewidth=3, 
                   label=f'主方向1: {angle1:.1f}°')
            ax.plot([cx, end_x2], [cy, end_y2], 'g-', linewidth=3, 
                   label=f'主方向2: {angle2:.1f}°')
            
            # 添加方向指示箭头
            ax.arrow(cx, cy, end_x1-cx, end_y1-cy, head_width=8, head_length=10, 
                    fc='blue', ec='blue', length_includes_head=True)
            ax.arrow(cx, cy, end_x2-cx, end_y2-cy, head_width=8, head_length=10, 
                    fc='green', ec='green', length_includes_head=True)
            
            # 添加图例
            ax.legend(loc='upper right', fontsize=10, framealpha=0.8)
            
            # 在图像上添加文本标注
            ax.text(0.02, 0.98, f'方向1: {angle1:.1f}°\n方向2: {angle2:.1f}°', 
                   transform=ax.transAxes, fontsize=12, verticalalignment='top',
                   bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))
        
        ax.set_xlim(0, W)
        ax.set_ylim(H, 0)  # 反转Y轴以匹配图像坐标
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        return True
    except Exception as e:
        log(f"[DIRECTION PLOT ERROR] 方向标注图生成失败: {e}")
        return False

def plot_3d_frequency_domain(mag_log, output_path, title_suffix=""):
    """绘制FFT频域三维分布图"""
    try:
        H, W = mag_log.shape
        crop_size = min(256, H//2, W//2)
        cy, cx = H//2, W//2
        y_start, y_end = cy - crop_size//2, cy + crop_size//2
        x_start, x_end = cx - crop_size//2, cx + crop_size//2
        
        mag_cropped = mag_log[y_start:y_end, x_start:x_end]
        
        Y, X = np.mgrid[0:mag_cropped.shape[0], 0:mag_cropped.shape[1]]
        
        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111, projection='3d')
        
        surf = ax.plot_surface(X, Y, mag_cropped, cmap='viridis', 
                              alpha=0.8, linewidth=0, antialiased=True)
        
        ax.set_xlabel('频率X')
        ax.set_ylabel('频率Y')
        ax.set_zlabel('对数幅度')
        ax.set_title(f'FFT频域三维分布{title_suffix}')
        
        fig.colorbar(surf, ax=ax, shrink=0.5, aspect=20, label='幅度值')
        
        ax.view_init(elev=30, azim=45)
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        return True
    except Exception as e:
        log(f"[3D PLOT ERROR] 三维图生成失败: {e}")
        return False

def save_individual_images(images, titles, output_dir, img_index, prefix):
    """保存单幅处理步骤图像"""
    try:
        for i, (img, title) in enumerate(zip(images, titles)):
            if img is None: continue
                
            fig, ax = plt.subplots(figsize=(8, 6))
            ax.imshow(img, cmap='gray')
            ax.set_title(f'{prefix}{chr(97+i)}) {title}', fontsize=14)
            ax.axis('off')
            
            output_path = os.path.join(output_dir, f"img{img_index:02d}_{prefix}{chr(97+i)}_{title.replace(' ', '_')}.png")
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            plt.close()
            
        return True
    except Exception as e:
        log(f"[INDIVIDUAL IMAGE ERROR] 单幅图保存失败: {e}")
        return False

def load_calibration(json_path):
    """加载标定参数"""
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        for key in ['px_per_mm', 'pixels_per_mm', 'pxPerMm']:
            if key in data:
                value = float(data[key])
                if value > 0: return value
        for key in ['mm_per_px', 'millimeters_per_pixel']:
            if key in data:
                value = float(data[key])
                if value > 0: return 1.0 / value
        raise ValueError("未找到有效的标定参数")
    except Exception as e:
        log(f"[CALIB ERROR] {e}")
        return 18.7

def load_images(directory):
    """加载图像文件"""
    image_extensions = ('.bmp', '.png', '.jpg', '.jpeg', '.tif', '.tiff')
    image_files = []
    for ext in image_extensions:
        pattern = os.path.join(directory, f"*{ext}")
        import glob
        image_files.extend(glob.glob(pattern))
        image_files.extend(glob.glob(pattern.upper()))
    image_files = sorted(list(set(image_files)))
    log(f"[SCAN] 找到 {len(image_files)} 个图像文件")
    return image_files

def read_grayscale(image_path):
    """读取灰度图像"""
    try:
        image = io.imread(image_path)
        if image.ndim == 3:
            image = color.rgb2gray(image)
            image = (image * 255).astype(np.uint8)
        elif image.dtype != np.uint8:
            image = image.astype(np.float32)
            image = image - np.min(image)
            if np.max(image) > 0: image = image / np.max(image)
            image = (image * 255).astype(np.uint8)
        return image
    except Exception as e:
        log(f"[READ ERROR] {image_path}: {e}")
        return None

def highpass_filter(gray_image, sigma=7.0):
    """高通滤波"""
    try:
        image_float = gray_image.astype(np.float32) / 255.0
        lowpass = filters.gaussian(image_float, sigma=sigma)
        highpass = image_float - lowpass
        highpass = highpass - np.min(highpass)
        if np.max(highpass) > 0: highpass = highpass / np.max(highpass)
        return (highpass * 255).astype(np.uint8)
    except Exception as e:
        log(f"[HIGHPASS ERROR] {e}")
        return gray_image

def enhanced_fft_processing():
    """增强的FFT处理流程"""
    log("=== 开始增强FFT处理 ===")
    ensure_dir(OUTPUT_DIR)
    
    individual_dir = os.path.join(OUTPUT_DIR, "individual_images")
    threed_dir = os.path.join(OUTPUT_DIR, "3d_plots")
    direction_dir = os.path.join(OUTPUT_DIR, "fiber_direction_plots")
    ensure_dir(individual_dir)
    ensure_dir(threed_dir)
    ensure_dir(direction_dir)
    
    px_per_mm = load_calibration(CALIB_JSON)
    if px_per_mm is None:
        log("[ERROR] 无法加载标定")
        return False
        
    image_files = load_images(INPUT_DIR)
    if not image_files:
        log("[ERROR] 未找到图像文件")
        return False
        
    if MAX_IMAGES and len(image_files) > MAX_IMAGES:
        image_files = image_files[:MAX_IMAGES]
        log(f"[TEST] 限制处理 {len(image_files)} 张图像")
    
    results = []
    
    for i, img_path in enumerate(image_files, 1):
        log(f"\n[处理 {i}/{len(image_files)}] {os.path.basename(img_path)}")
        
        # 初始化纹理方向变量
        angle1, angle2, significance = np.nan, np.nan, 0.0
        
        # 1. 读取图像
        gray_orig = read_grayscale(img_path)
        if gray_orig is None: continue
            
        H, W = gray_orig.shape
        log(f"      尺寸: {W}x{H}")
        
        # 2. 高通滤波
        gray_hp = highpass_filter(gray_orig, sigma=9.0)
        
        # 3. FFT分析
        mag_log, F_shifted = fft_analysis(gray_orig)
        if mag_log is not None:
            plot_3d_frequency_domain(mag_log, 
                os.path.join(threed_dir, f"3d_fft_{i:02d}.png"),
                f" - 图像{i:02d}")
        
        # 4. 旋转角度估计
        rotation_angle = estimate_rotation_angle(gray_hp)
        log(f"      旋转角度: {rotation_angle:.1f}°")
        
        # 5. 图像旋转
        try:
            gray_rotated = transform.rotate(gray_hp, angle=rotation_angle, 
                                          resize=False, mode='edge')
            gray_rotated = (gray_rotated * 255).astype(np.uint8)
        except Exception as e:
            log(f"      旋转失败: {e}")
            gray_rotated = gray_hp
        
        # 6. 陷波滤波
        gray_notched, num_peaks = notch_filter(gray_rotated, num_peaks=4, radius=6)
        log(f"      去除频谱峰值: {num_peaks}个")
        
        # 7. 最终处理
        gray_final = highpass_filter(gray_notched, sigma=5.0)
        
        # 8. 保存单幅图像
        process_images = [gray_orig, gray_hp, gray_rotated, gray_notched, gray_final]
        process_titles = ["原始图像", "高通滤波", "旋转校正", "陷波滤波", "最终处理"]
        
        save_individual_images(process_images, process_titles, 
                              individual_dir, i, "处理步骤")
        
        # 9. 纹理分析
        half_tile = TILE_PX // 2
        if H > TILE_PX and W > TILE_PX:
            center_y, center_x = H//2, W//2
            y0, y1 = center_y - half_tile, center_y + half_tile
            x0, x1 = center_x - half_tile, center_x + half_tile
            
            if y0 >= 0 and y1 <= H and x0 >= 0 and x1 <= W:
                test_patch = gray_final[y0:y1, x0:x1]
                angle1, angle2, sig = analyze_texture_orientation(test_patch)
                significance = sig
                
                if np.isfinite(angle1) and np.isfinite(angle2):
                    log(f"      纹理方向: {angle1:.1f}°, {angle2:.1f}° (显著性: {significance:.3f})")
                    results.append({
                        'image': os.path.basename(img_path),
                        'rotation_angle': rotation_angle,
                        'peaks_removed': num_peaks,
                        'angle1': angle1,
                        'angle2': angle2,
                        'significance': significance
                    })
                    
                    # 10. 生成带纤维方向标注的FFT频谱图
                    if mag_log is not None:
                        direction_path = os.path.join(direction_dir, f"fiber_direction_{i:02d}.png")
                        success = plot_fft_spectrum_with_directions(
                            mag_log, angle1, angle2, direction_path, f" - 图像{i:02d}"
                        )
                        if success:
                            log(f"      💾 纤维方向标注图: {direction_path}")
        
        # 11. 保存综合调试图
        if i <= 3:
            fig, axes = plt.subplots(2, 3, figsize=(15, 10))
            images = [gray_orig, gray_hp, gray_rotated, gray_notched, gray_final]
            titles = ["a) 原始图像", "b) 高通滤波", "c) 旋转校正", "d) 陷波滤波", "e) 最终处理"]
            
            for ax, img, title in zip(axes.flat[:5], images, titles):
                ax.imshow(img, cmap='gray')
                ax.set_title(title, fontsize=12)
                ax.axis('off')
            
            # FFT频谱图（带方向标注）
            if mag_log is not None:
                axes[1, 2].imshow(mag_log, cmap='hot')
                axes[1, 2].set_title("f) FFT幅度谱", fontsize=12)
                axes[1, 2].axis('off')
                
                # 在频谱图上标注纤维方向
                if np.isfinite(angle1) and np.isfinite(angle2):
                    H_spectrum, W_spectrum = mag_log.shape
                    cy, cx = H_spectrum // 2, W_spectrum // 2
                    r = min(H_spectrum, W_spectrum) // 4
                    
                    ang1_rad = np.deg2rad(angle1)
                    ang2_rad = np.deg2rad(angle2)
                    
                    end_x1 = cx + r * np.cos(ang1_rad)
                    end_y1 = cy + r * np.sin(ang1_rad)
                    end_x2 = cx + r * np.cos(ang2_rad)
                    end_y2 = cy + r * np.sin(ang2_rad)
                    
                    axes[1, 2].plot([cx, end_x1], [cy, end_y1], 'b-', linewidth=2, 
                                   label=f'方向1: {angle1:.1f}°')
                    axes[1, 2].plot([cx, end_x2], [cy, end_y2], 'g-', linewidth=2, 
                                   label=f'方向2: {angle2:.1f}°')
                    axes[1, 2].legend(loc='upper right', fontsize=8)
            
            plt.suptitle(f"图像处理流程 - 图像{i:02d}", fontsize=16)
            plt.tight_layout()
            debug_path = os.path.join(OUTPUT_DIR, f"debug_comprehensive_{i:02d}.png")
            plt.savefig(debug_path, dpi=120, bbox_inches='tight')
            plt.close()
            log(f"      💾 综合调试图: {debug_path}")
    
    # 保存结果
    if results:
        df = pd.DataFrame(results)
        csv_path = os.path.join(OUTPUT_DIR, "fiber_direction_results.csv")
        df.to_csv(csv_path, index=False, encoding='utf-8-sig')
        log(f"\n💾 结果保存: {csv_path}")
        
        valid_results = [r for r in results if r['significance'] > 0.1]
        log(f"📊 有效分析: {len(valid_results)}/{len(results)}")
        
        if valid_results:
            avg_sig = np.mean([r['significance'] for r in valid_results])
            log(f"📈 平均显著性: {avg_sig:.3f}")
    
    log(f"\n📁 输出目录结构:")
    log(f"   {OUTPUT_DIR}/")
    log(f"   ├── individual_images/      # 单幅处理图像")
    log(f"   ├── 3d_plots/              # 三维频域图")
    log(f"   ├── fiber_direction_plots/ # 纤维方向标注图")
    log(f"   ├── debug_*.png            # 综合调试图")
    log(f"   └── fiber_direction_results.csv # 分析结果")
    
    return True

if __name__ == "__main__":
    try:
        log("🚀 增强FFT处理启动")
        success = enhanced_fft_processing()
        if success: log("✅ 处理完成")
        else: log("❌ 处理失败")
    except KeyboardInterrupt:
        log("⏹ 用户中断")
    except Exception as e:
        log(f"💥 未处理异常: {e}")
        traceback.print_exc()
    finally:
        log("🏁 程序结束")
