#!/usr/bin/env python3
"""
SD v1.4 val/ai 解压器 (v2 — 正确的分卷顺序)
按 .zNN 扩展名排序：z01 → z02 → ... → .zip
"""
import os, re, glob, time, mmap, zipfile

GEN_DIR = "/media/oyp/数据/Projects/DuetGuard/TriSigGuard/data/GenImage/stable_diffusion_v_1_4"
TMP = "/media/oyp/数据/Projects/DuetGuard/TriSigGuard/data/GenImage/tmp"
OUT = os.path.join(GEN_DIR, "val", "ai")
os.makedirs(OUT, exist_ok=True)
os.makedirs(TMP, exist_ok=True)

# 发现所有分卷
files = [f for f in os.listdir(GEN_DIR) if f.startswith('imagenet_ai_0419_sdv4-')]

# 按 .zNN 扩展名排序（z01 第一，.zip 最后）
def sort_key(fname):
    m = re.match(r'imagenet_ai_0419_sdv4-(\d+)\.(.+)$', fname)
    vol = int(m.group(1)) if m else 999
    ext = m.group(2) if m else ''
    if ext == 'zip':
        return (999, 0, vol, fname)
    znum = int(ext[1:]) if ext.startswith('z') and ext[1:].isdigit() else 0
    return (znum, vol, 0, fname)

parts = sorted(files, key=sort_key)
print(f"分卷顺序 ({len(parts)}):")
for i, p in enumerate(parts, 1):
    print(f"  {i:2d}. {p}")

total_size = sum(os.path.getsize(os.path.join(GEN_DIR, p)) for p in parts)
print(f"总大小: {total_size / 1024**3:.1f}GB")

# 合并
combined = os.path.join(TMP, "sdv4_merged.zip")
print("\n合并分卷...")
t0 = time.time()
with open(combined, 'wb') as out:
    for p in parts:
        path = os.path.join(GEN_DIR, p)
        sz = os.path.getsize(path)
        print(f"  {p} ({sz/(1024**3):.1f}GB)...", end=' ', flush=True)
        with open(path, 'rb') as f:
            while True:
                buf = f.read(64*1024*1024)
                if not buf: break
                out.write(buf)
        print("ok")
merged_sz = os.path.getsize(combined)
print(f"合并完成: {merged_sz/(1024**3):.1f}GB ({time.time()-t0:.0f}s)")

# 原地修复多盘标志（用文件 seek 代替 mmap，节省内存）
print("\n修复多盘标志...")
t1 = time.time()
fixed = 0
buf_size = 64*1024*1024
with open(combined, 'r+b') as f:
    # PK\x05\x06 (EOCD): offset 4 = disk number
    # PK\x06\x06 (ZIP64 EOCD): offset 16 = disk number (8 bytes)
    # PK\x06\x07 (ZIP64 locator): offset 4 = disk (4 bytes), offset 16 = total disks (4 bytes)
    patterns = [
        (b'PK\x05\x06', [4], [b'\x00\x00\x00\x00']),
        (b'PK\x06\x06', [16], [b'\x00\x00\x00\x00\x00\x00\x00\x00']),
        (b'PK\x06\x07', [4, 16], [b'\x00\x00\x00\x00', b'\x01\x00\x00\x00']),
    ]
    pos = 0
    while pos < merged_sz:
        f.seek(pos)
        data = f.read(buf_size)
        if not data: break
        for sig, offsets, values in patterns:
            search_pos = 0
            while True:
                idx = data.find(sig, search_pos)
                if idx < 0: break
                file_pos = pos + idx
                for off, val in zip(offsets, values):
                    f.seek(file_pos + off)
                    f.write(val)
                fixed += 1
                search_pos = idx + 1
        pos += len(data) - max(len(s) for s,_ ,_ in patterns)  # 重叠搜索
print(f"  修复 {fixed} 个标志 ({time.time()-t1:.0f}s)")

# 验证
print("\n验证合并文件...")
try:
    with zipfile.ZipFile(combined) as zf:
        names = zf.namelist()
        val_ai = [n for n in names if '/val/ai/' in n and not n.endswith('/')]
        print(f"  zip 有效! 共 {len(names)} 条目, val/ai/: {len(val_ai)} 文件")
except Exception as e:
    print(f"  zip 无效: {e}")
    # 试试看是不是还有多盘标志没修好
    print("  检查未修复的多盘标志...")
    with open(combined, 'rb') as f:
        data = f.read(65536)
        for sig_name, sig in [('EOCD', b'PK\x05\x06'), ('ZIP64 EOCD', b'PK\x06\x06'), ('ZIP64 locator', b'PK\x06\x07')]:
            pos = data.find(sig)
            if pos >= 0:
                print(f"    发现 {sig_name} 在偏移 {pos}")
    exit(1)

# 解压
print("\n解压 val/ai/*.png...")
t0 = time.time()
with zipfile.ZipFile(combined) as zf:
    total = len(val_ai)
    success = 0
    fail = 0
    for i, name in enumerate(val_ai):
        try:
            data = zf.read(name)
            out_path = os.path.join(OUT, os.path.basename(name))
            with open(out_path, 'wb') as f:
                f.write(data)
            success += 1
        except Exception as e:
            fail += 1
            if fail <= 5:
                print(f"\n  错误 [{i}]: {name} -> {e}")
        if (i+1) % 500 == 0:
            print(f"  {i+1}/{total} (成功:{success}, 失败:{fail})...", end='\r')

count = len([f for f in os.listdir(OUT) if f.endswith('.png')])
print(f"\n解压完成: 成功 {success}, 失败 {fail}, 共 {count} 张 PNG ({time.time()-t0:.0f}s)")

# 清理
os.remove(combined)
print("临时文件已清理")

# COCO 链接
coco = "/media/oyp/数据/Projects/DuetGuard/data/coco/val2017"
nat = os.path.join(GEN_DIR, "val", "nature")
if os.path.isdir(coco):
    if os.path.islink(nat): os.unlink(nat)
    os.symlink(coco, nat)
    print(f"nature -> COCO")

print(f"\n✅ SD v1.4 完成! {count} 张 AI 图")
