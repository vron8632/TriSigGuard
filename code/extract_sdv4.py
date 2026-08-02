#!/usr/bin/env python3
"""
SD v1.4 val/ai 解压器
合并分卷 → mmap 修复 → 解压 val/ai/*.png
"""
import os, struct, zlib, time, mmap

GEN_DIR = "/media/oyp/数据/Projects/DuetGuard/TriSigGuard/data/GenImage/stable_diffusion_v_1_4"
TMP = "/media/oyp/数据/Projects/DuetGuard/TriSigGuard/data/GenImage/tmp"
OUT = os.path.join(GEN_DIR, "val", "ai")
os.makedirs(OUT, exist_ok=True)
os.makedirs(TMP, exist_ok=True)

# 合并
parts = [
    os.path.join(GEN_DIR, "imagenet_ai_0419_sdv4-001.z05"),
    os.path.join(GEN_DIR, "imagenet_ai_0419_sdv4-001.z26"),
    os.path.join(GEN_DIR, "imagenet_ai_0419_sdv4-002.z24"),
    os.path.join(GEN_DIR, "imagenet_ai_0419_sdv4-003.zip"),
]

combined = os.path.join(TMP, "sdv4_merged.zip")
print("合并分卷...")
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
print(f"合并完成: {os.path.getsize(combined)/(1024**3):.1f}GB ({time.time()-t0:.0f}s)")

# mmap 修复多盘标志
print("修复多盘标志...")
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
import zipfile
print("解压 val/ai/*.png...")
t0 = time.time()
with zipfile.ZipFile(combined) as zf:
    names = zf.namelist()
    val_ai = [n for n in names if '/val/ai/' in n and not n.endswith('/')]
    total = len(val_ai)
    print(f"  找到 {total} 个文件")
    for i, name in enumerate(val_ai):
        try:
            data = zf.read(name)
            with open(os.path.join(OUT, os.path.basename(name)), 'wb') as f:
                f.write(data)
        except: pass
        if (i+1) % 500 == 0:
            print(f"  {i+1}/{total}...", end='\r')

count = len([f for f in os.listdir(OUT) if f.endswith('.png')])
print(f"\n解压完成: {count} 张 ({time.time()-t0:.0f}s)")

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
