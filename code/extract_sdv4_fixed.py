#!/usr/bin/env python3
"""
SD v1.4 val/ai 解压器 (修复版)
自动发现所有分卷 → 按顺序合并 → mmap 修复 → 解压 val/ai/*.png
"""
import os, glob, time, mmap, zipfile

GEN_DIR = "/media/oyp/数据/Projects/DuetGuard/TriSigGuard/data/GenImage/stable_diffusion_v_1_4"
TMP = "/media/oyp/数据/Projects/DuetGuard/TriSigGuard/data/GenImage/tmp"
OUT = os.path.join(GEN_DIR, "val", "ai")
os.makedirs(OUT, exist_ok=True)
os.makedirs(TMP, exist_ok=True)

# 自动发现所有分卷，按文件名排序
parts = sorted(glob.glob(os.path.join(GEN_DIR, "imagenet_ai_0419_sdv4-*")))
print(f"发现 {len(parts)} 个分卷")
total_size = sum(os.path.getsize(p) for p in parts)
print(f"总大小: {total_size / 1024**3:.1f}GB")

# 合并
combined = os.path.join(TMP, "sdv4_merged.zip")
print("\n合并分卷...")
t0 = time.time()
with open(combined, 'wb') as out:
    for p in parts:
        sz = os.path.getsize(p)
        print(f"  {os.path.basename(p)} ({sz/(1024**3):.1f}GB)...", end=' ', flush=True)
        with open(p, 'rb') as f:
            while True:
                buf = f.read(64*1024*1024)
                if not buf: break
                out.write(buf)
        print("ok")
merged_sz = os.path.getsize(combined)
print(f"合并完成: {merged_sz/(1024**3):.1f}GB ({time.time()-t0:.0f}s)")

# mmap 修复多盘标志
print("\n修复多盘标志...")
with open(combined, 'r+b') as f:
    mm = mmap.mmap(f.fileno(), 0)
    fixed = 0
    for sig, patches in [
        (b'PK\x05\x06', [(4, b'\x00\x00\x00\x00')]),
        (b'PK\x06\x06', [(16, b'\x00\x00\x00\x00\x00\x00\x00\x00')]),
        (b'PK\x06\x07', [(4, b'\x00\x00\x00\x00'), (16, b'\x01\x00\x00\x00')]),
    ]:
        pos = 0
        while True:
            pos = mm.find(sig, pos)
            if pos < 0: break
            for off, data in patches:
                mm[pos+off:pos+off+len(data)] = data
            fixed += 1; pos += 1
    mm.close()
print(f"  修复 {fixed} 个标志")

# 解压
print("\n解压 val/ai/*.png...")
t0 = time.time()
with zipfile.ZipFile(combined) as zf:
    names = zf.namelist()
    val_ai = [n for n in names if '/val/ai/' in n and not n.endswith('/')]
    total = len(val_ai)
    print(f"  找到 {total} 个文件")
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
