#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
批量 OU-MLE 相关长度估计（名义单胞尺寸 2.05 mm；多参数组；无命令行）
- 优先调用 deal.py 的 FFT 预测（主方向、pitch、预处理图）
- 若 deal.py 不兼容或缺失相应函数，则回退到脚本内置的 FFT 预处理（可关）
- CSV 新增：fft_angle_deg, fft_pitch_mm, fft_used(deal/builtin/none), fft_notch_cnt
"""

import os, re, glob, csv, sys, json, math
from pathlib import Path

# -------- 实时输出（更利于查看进度） --------
try:
    sys.stdout.reconfigure(line_buffering=True)
except Exception:
    pass
def log(s): print(s, flush=True)

# ========================= 用户可改参数区 =========================
# 子图目录（建议直接填你的 patches 目录；留空则在 zitu_root 下自动找最新时间目录）
patch_dir  = r"D:\aim\length-deal\Data\zitu\20251111_202819\patches"
# 若上面留空，则在这个根目录下自动选“最新时间目录”的 patches
zitu_root  = r"D:\aim\length-deal\Data\zitu"

# 标定 JSON（内含 px_per_mm 或 mm_per_px）
calib_json = r"D:\aim\length-deal\calibration_result.json"

# 输出 CSV 路径（建议一个文件名；若给目录则写入 ou_multi_params.csv）
out_csv    = r"D:\aim\length-deal\Data\xiangguan-length\ou_multi_params.csv"

# 名义单胞尺寸（mm，用于把 L 换算成“单胞数”）
NOMINAL_CELL_MM = 2.05

# 多组参数（spacing_mm, patch_mm）
PARAM_SETS = [
    (5.0, 3.0),
    (6.0, 3.0),
    (7.0, 3.0),
    (8.0, 3.0),
    (5.0, 2.0),
    (6.0, 2.0),
    (7.0, 2.0),
    (8.0, 2.0),
]

# 相关长度“下界”（mm），脚本会连同历史 1.0mm 一起识别为下界候选用于剔除
MIN_ELL_MM = 0.3

# —— FFT 预处理选项 ——
USE_DEAL_FFT        = True   # 优先使用 deal.py
FALLBACK_BUILTIN_FFT= True   # 若 deal.py 不可用，是否回退到内置 FFT 预处理
SAVE_TMP_DIR_NAME   = "_fft_pre"   # 预处理临时图像的目录名（写在输出目录旁边）
# =================================================================

# 导入 OU-MLE 核心
from ou_mle import run as ou_run

# ---------------------- 工具函数 ----------------------
def find_latest_run(root):
    if not os.path.isdir(root): return None
    pat = re.compile(r"^\d{8}_\d{6}$")
    cands = [d for d in os.listdir(root) if pat.match(d) and os.path.isdir(os.path.join(root, d))]
    if not cands: return None
    cands.sort(reverse=True)
    return os.path.join(root, cands[0])

def collect_images(pdir):
    imgs = []
    for e in ("*.png","*.bmp","*.jpg","*.jpeg","*.tif","*.tiff"):
        imgs.extend(glob.glob(os.path.join(pdir, e)))
    return sorted(imgs)

def normalize_out_csv(p):
    p = os.path.normpath(p)
    # 如果 p 是目录，写入该目录下的默认文件名
    if os.path.isdir(p):
        Path(p).mkdir(parents=True, exist_ok=True)
        return os.path.join(p, "ou_multi_params.csv")
    # 确保上级目录存在
    Path(os.path.dirname(p) or ".").mkdir(parents=True, exist_ok=True)
    # 没有扩展名则补 .csv
    if os.path.splitext(p)[1] == "":
        p = p + ".csv"
    return p

def load_px_per_mm(calib_path):
    """从 JSON 中读取 px_per_mm 或 mm_per_px；失败则返回 None"""
    try:
        with open(calib_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return None
    # 先找 px_per_mm
    def _to_float(x):
        try: return float(x)
        except: return None
    def _find(d, keys):
        if isinstance(d, dict):
            for k in keys:
                if k in d:
                    v = _to_float(d[k])
                    if v is not None and math.isfinite(v): return v
            for v in d.values():
                val = _find(v, keys)
                if val is not None: return val
        elif isinstance(d, (list,tuple)):
            for v in d:
                val = _find(v, keys)
                if val is not None: return val
        return None
    v = _find(data, ["px_per_mm","pixels_per_mm","pxPerMm"])
    if v is not None and v>0: return v
    # 再找 mm_per_px
    w = _find(data, ["mm_per_px","millimeters_per_pixel","mmPerPx"])
    if w is not None and w>0: return 1.0/w
    return None

# ---------- 兼容地调用 deal.py 的 FFT 预测 ----------
def call_deal_fft(img_path, px_per_mm, tmp_root):
    """
    统一入口调用 deal.py：
    期望（优先）存在函数：
      1) fft_estimate(img_path, px_per_mm: float, out_dir=None, notch=True)
         -> (angle_deg, pitch_mm, preproc_path 或 None)
      2) preprocess_for_ou(img_path, tmp_root)
         -> (preproc_path, rot_deg, did_notch, notch_cnt)  # pitch 不一定有
    返回字典：
      {'ok':bool, 'used':'deal'/'none', 'img':path, 'angle_deg':float or '',
       'pitch_mm':float or '', 'notch_cnt':int or 0}
    """
    try:
        import deal  # 直接导入用户的 deal.py
    except Exception:
        return {'ok': False, 'used':'none', 'img': img_path,
                'angle_deg':'', 'pitch_mm':'', 'notch_cnt':0}

    # 1) fft_estimate 优先
    if hasattr(deal, "fft_estimate"):
        try:
            # 优先尝试带 out_dir、notch 的全参签名
            angle, pitch, pre = deal.fft_estimate(img_path, px_per_mm=px_per_mm, out_dir=tmp_root, notch=True)
        except TypeError:
            # 简化签名
            try:
                angle, pitch, pre = deal.fft_estimate(img_path, px_per_mm)
            except Exception:
                angle = pitch = pre = None
        except Exception:
            angle = pitch = pre = None
        if angle is not None:
            img_for_ou = pre if (isinstance(pre, str) and os.path.isfile(pre)) else img_path
            return {'ok': True, 'used':'deal', 'img': img_for_ou,
                    'angle_deg': float(angle) if angle is not None else '',
                    'pitch_mm': float(pitch) if pitch is not None else '',
                    'notch_cnt': 0}

    # 2) preprocess_for_ou 作为备选
    if hasattr(deal, "preprocess_for_ou"):
        try:
            pre, rot_deg, did_notch, notch_cnt = deal.preprocess_for_ou(img_path, tmp_root)
            img_for_ou = pre if (isinstance(pre, str) and os.path.isfile(pre)) else img_path
            return {'ok': True, 'used':'deal', 'img': img_for_ou,
                    'angle_deg': float(rot_deg), 'pitch_mm':'',
                    'notch_cnt': int(notch_cnt) if did_notch else 0}
        except Exception:
            pass

    # 都不可用
    return {'ok': False, 'used':'none', 'img': img_path,
            'angle_deg':'', 'pitch_mm':'', 'notch_cnt':0}

# ---------- 内置（可选）FFT 预处理：对齐 + 谱峰陷波 ----------
# 仅在 FALLBACK_BUILTIN_FFT=True 且 deal 失败时使用
def builtin_fft_preprocess(img_path, tmp_root):
    try:
        import numpy as np
        from skimage import io, color, transform as tf
        from skimage.feature import peak_local_max
    except Exception as e:
        # skimage 不可用则直接放弃
        return {'ok': False, 'used':'none', 'img': img_path,
                'angle_deg':'', 'pitch_mm':'', 'notch_cnt':0}

    def _read_gray_u8(path):
        im = io.imread(path)
        if im.ndim == 3:
            im = color.rgb2gray(im)
            im = (im*255.0).astype(np.uint8)
        elif im.dtype != np.uint8:
            im = (im.astype(np.float32)/max(1.0, float(im.max()))) * 255.0
            im = im.astype(np.uint8)
        return im

    def _fft_mag_log(gray):
        f = np.fft.fft2(gray)
        fshift = np.fft.fftshift(f)
        mag = np.abs(fshift).astype(np.float32)
        mag = np.log1p(mag)
        return mag, fshift

    def _angular_energy(mag, step_deg=1.0, rmin_frac=0.1, rmax_frac=0.45):
        H, W = mag.shape
        cy, cx = H//2, W//2
        Rmax = min(cy, cx)
        rmin = int(Rmax * rmin_frac)
        rmax = int(Rmax * rmax_frac)
        Y, X = np.ogrid[:H, :W]
        R = np.sqrt((Y-cy)**2 + (X-cx)**2)
        ring = (R >= rmin) & (R <= rmax)
        mag2 = np.zeros_like(mag); mag2[ring] = mag[ring]
        angles = np.arange(0, 180, step_deg)
        scores = []
        for a in angles:
            rot = tf.rotate(mag2, angle=a, resize=False, mode="edge", preserve_range=True).astype(np.float32)
            scores.append(np.sum(rot, axis=0).mean())
        scores = np.array(scores)
        best = angles[np.argmax(scores)]
        return float(best)

    def _rotate_spatial(gray, best_angle_deg):
        # 频谱角 ⟂ 空间纤维方向，这里旋转 -(best-90°) 使纤维趋于水平
        rot_deg = -(best_angle_deg - 90.0)
        rot = tf.rotate(gray, angle=rot_deg, resize=False, mode="edge", preserve_range=True).astype(np.uint8)
        return rot, rot_deg

    def _find_topk_peaks(mag_log, k=4, guard_cx=12):
        H, W = mag_log.shape
        cy, cx = H//2, W//2
        mask = np.ones_like(mag_log, dtype=bool)
        Y, X = np.ogrid[:H, :W]
        mask[np.sqrt((Y-cy)**2+(X-cx)**2) < guard_cx] = False
        coords = peak_local_max(mag_log, min_distance=8, threshold_rel=0.6, exclude_border=True, labels=mask)
        if len(coords) == 0: return []
        vals = [mag_log[r, c] for r, c in coords]
        order = np.argsort(vals)[::-1][:k]
        return [coords[i] for i in order]

    def _apply_notch(gray, topk=4, radius=6):
        mag_log, fshift = _fft_mag_log(gray)
        H, W = mag_log.shape
        cy, cx = H//2, W//2
        peaks = _find_topk_peaks(mag_log, k=topk)
        if len(peaks) == 0:
            return gray, 0
        Y, X = np.ogrid[:H, :W]
        mask = np.ones_like(fshift, dtype=np.float32)
        for (r, c) in peaks:
            rr = (Y - r)**2 + (X - c)**2
            rr_sym = (Y - (H-1-r))**2 + (X - (W-1-c))**2
            mask[rr <= (radius**2)] = 0.0
            mask[rr_sym <= (radius**2)] = 0.0
        fshift2 = fshift * mask
        f2 = np.fft.ifftshift(fshift2)
        rec = np.fft.ifft2(f2)
        rec = np.real(rec)
        rec = rec - rec.min()
        if rec.max() > 0: rec = rec/rec.max()
        rec = (rec*255.0).astype(np.uint8)
        return rec, len(peaks)

    gray = _read_gray_u8(img_path)
    mag, _ = _fft_mag_log(gray)
    best = _angular_energy(mag, 1.0, 0.1, 0.45)
    rot, rot_deg = _rotate_spatial(gray, best)
    rec, notch_cnt = _apply_notch(rot, topk=4, radius=6)

    tmp_dir = Path(tmp_root); tmp_dir.mkdir(parents=True, exist_ok=True)
    out_path = tmp_dir / (Path(img_path).stem + "_fftprep.png")
    from skimage import io as _io
    _io.imsave(str(out_path), rec)
    return {'ok': True, 'used':'builtin', 'img': str(out_path),
            'angle_deg': float(rot_deg), 'pitch_mm':'', 'notch_cnt': int(notch_cnt)}

# ---------- 解析 OU 结果（兼容不同键名） ----------
def pick_float(res, keys):
    for k in keys:
        if k in res and res[k] is not None:
            try: return float(res[k])
            except: pass
    return None

def parse_result(res, nominal_cell_mm):
    # 优先相关长度（mm），否则用频率（1/mm）反推
    Lx_mm = pick_float(res, ["ell_x_warp_mm","ell_x_mm","Lx_mm","ell_warp_mm"])
    Ly_mm = pick_float(res, ["ell_y_weft_mm","ell_y_mm","Ly_mm","ell_weft_mm"])
    cx    = pick_float(res, ["cx","c1_hat","c_x","c_warp","c1_warp_dir_mm^-1","lambda_x_inv","lambda1_inv"])
    cy    = pick_float(res, ["cy","c2_hat","c_y","c_weft","c2_weft_dir_mm^-1","lambda_y_inv","lambda2_inv"])
    if Lx_mm is None and cx is not None and cx > 0: Lx_mm = 1.0 / cx
    if Ly_mm is None and cy is not None and cy > 0: Ly_mm = 1.0 / cy
    if Lx_mm is None or Ly_mm is None:
        raise KeyError(f"缺少可解析的相关长度/频率（现有键：{list(res.keys())}）")
    return (Lx_mm, Ly_mm, Lx_mm/nominal_cell_mm, Ly_mm/nominal_cell_mm, cx, cy)

# ---------------------- 主流程 ----------------------
def main():
    # 解析子图目录
    _patch_dir = (patch_dir or "").strip()
    if not _patch_dir:
        latest = find_latest_run(zitu_root)
        if latest is None:
            log(f"[错误] 在 {zitu_root} 下未找到时间目录（YYYYMMDD_HHMMSS）。请填写 patch_dir。"); return
        _patch_dir = os.path.join(latest, "patches")
        log(f"[INFO] 自动选择最新时间目录：{latest}")
    if not os.path.isdir(_patch_dir):
        log(f"[错误] 子图目录不存在：{_patch_dir}"); return

    out_csv_path = normalize_out_csv(out_csv)
    imgs = collect_images(_patch_dir)
    if not imgs:
        log(f"[错误] {_patch_dir} 下未找到子图。"); return

    px_per_mm = load_px_per_mm(calib_json)
    if px_per_mm is None:
        log(f"[警告] 未能从 {calib_json} 读取 px_per_mm / mm_per_px；deal.py 若需要像素密度可能无法使用。")

    log("====== 运行参数 ======")
    log(f"[PATCH] {_patch_dir}")
    log(f"[CALIB] {calib_json} | px_per_mm={px_per_mm if px_per_mm is not None else 'N/A'}")
    log(f"[BOUND] min_ell_mm={MIN_ELL_MM}（统计剔除时还会把 1.0 视作候选下界）")
    log(f"[SETS ] {PARAM_SETS}")
    log(f"[OUT  ] {out_csv_path}")
    log(f"[FFT  ] USE_DEAL_FFT={USE_DEAL_FFT} | FALLBACK_BUILTIN_FFT={FALLBACK_BUILTIN_FFT}")
    log("================================\n")

    # 写表头
    with open(out_csv_path, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow([
            "file","param_id","spacing_mm","patch_mm",
            "Lx_mm","Ly_mm","Lx_cell","Ly_cell","cx(1/mm)","cy(1/mm)",
            "success","message",
            "fft_angle_deg","fft_pitch_mm","fft_used","fft_notch_cnt"
        ])

    total = len(imgs) * len(PARAM_SETS)
    done = 0

    # 预处理临时目录（放在输出 CSV 同级目录旁）
    tmp_root = os.path.join(os.path.dirname(out_csv_path), SAVE_TMP_DIR_NAME)
    Path(tmp_root).mkdir(parents=True, exist_ok=True)

    for i, img_path in enumerate(imgs, 1):
        fname = os.path.basename(img_path)

        # 1) FFT 预处理（deal.py 优先；失败则内置；都失败则原图）
        fft_used = "none"; angle_deg = ""; pitch_mm = ""; notch_cnt = 0
        img_for_ou = img_path
        if USE_DEAL_FFT and px_per_mm is not None:
            info = call_deal_fft(img_path, px_per_mm, tmp_root)
            if info.get('ok', False):
                fft_used   = info.get('used','deal')
                img_for_ou = info.get('img', img_path)
                angle_deg  = info.get('angle_deg','')
                pitch_mm   = info.get('pitch_mm','')
                notch_cnt  = info.get('notch_cnt',0)
        if (fft_used == "none") and FALLBACK_BUILTIN_FFT:
            info2 = builtin_fft_preprocess(img_path, tmp_root)
            if info2.get('ok', False):
                fft_used   = info2.get('used','builtin')
                img_for_ou = info2.get('img', img_path)
                angle_deg  = info2.get('angle_deg','')
                notch_cnt  = info2.get('notch_cnt',0)

        for pid, (sp_mm, pa_mm) in enumerate(PARAM_SETS, 1):
            try:
                # 带 min_ell_mm / nominal_cell 的新签名优先
                try:
                    res = ou_run(img_for_ou, calib_json,
                                 spacing_mm=sp_mm, patch_size_mm=pa_mm,
                                 nominal_cell_mm=NOMINAL_CELL_MM,
                                 out_json=None, min_ell_mm=MIN_ELL_MM)
                except TypeError:
                    # 逐级回退
                    try:
                        res = ou_run(img_for_ou, calib_json,
                                     spacing_mm=sp_mm, patch_size_mm=pa_mm,
                                     nominal_cell_mm=NOMINAL_CELL_MM,
                                     out_json=None)
                    except TypeError:
                        res = ou_run(img_for_ou, calib_json,
                                     spacing_mm=sp_mm, patch_size_mm=pa_mm)
                Lx_mm, Ly_mm, Lx_cell, Ly_cell, cx, cy = parse_result(res, NOMINAL_CELL_MM)
                success, message = True, str(res.get("message","OK"))
            except Exception as e:
                Lx_mm = Ly_mm = Lx_cell = Ly_cell = cx = cy = ""
                success, message = False, str(e)

            # 写一行
            with open(out_csv_path, "a", newline="", encoding="utf-8") as f:
                wr = csv.writer(f)
                wr.writerow([
                    fname, pid, sp_mm, pa_mm,
                    Lx_mm, Ly_mm, Lx_cell, Ly_cell, cx, cy,
                    success, message,
                    angle_deg, pitch_mm, fft_used, notch_cnt
                ])

            done += 1
            if success:
                print(f"[{done:4d}/{total}] {fname} | set#{pid} "
                      f"→ Lx={Lx_mm if Lx_mm=='' else f'{Lx_mm:.3f}'} mm "
                      f"({Lx_cell if Lx_cell=='' else f'{Lx_cell:.2f}'} cell), "
                      f"Ly={Ly_mm if Ly_mm=='' else f'{Ly_mm:.3f}'} mm "
                      f"({Ly_cell if Ly_cell=='' else f'{Ly_cell:.2f}'} cell) "
                      f"| FFT({fft_used}) ang={angle_deg} pitch={pitch_mm} notch={notch_cnt}")
            else:
                print(f"[{done:4d}/{total}] {fname} | set#{pid} 失败：{message} | FFT({fft_used})")

    log("\n完成。结果 CSV： " + out_csv_path)

if __name__ == "__main__":
    main()


#conda run python -u "D:\aim\length-deal\batch_ou_mle_use_2p05_nocli.py"
