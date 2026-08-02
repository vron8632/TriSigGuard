#!/usr/bin/env python3
"""
GenImage ZIP 扫描解压器 v5
跳过中央目录, 顺序扫描 PK\x03\x04 本地文件头直接提取
支持分卷: 读取 .z01.z02....zip 作为连续流
"""
import os, struct, time, zlib

GENIMAGE_DIR = "/media/oyp/数据/Projects/DuetGuard/TriSigGuard/data/GenImage"
COCO_VAL = "/media/oyp/数据/Projects/DuetGuard/data/coco/val2017"

GENERATORS = [
    ("BigGAN",              "BigGAN",                "imagenet_ai_0419_biggan"),
    ("SD v1.4",             "stable_diffusion_v_1_4", "imagenet_ai_0419_sdv4"),
    ("Midjourney",          "Midjourney",            "imagenet_midjourney"),
    ("ADM",                 "ADM",                   "imagenet_ai_0508_adm"),
]


def scan_and_extract(name, gen_dir, prefix):
    print(f"\n{'='*50}")
    print(f"  {name}")
    print(f"{'='*50}")
    
    val_ai = os.path.join(gen_dir, "val", "ai")
    if os.path.isdir(val_ai) and len([f for f in os.listdir(val_ai) if f.endswith('.png')]) > 100:
        print(f"  ✅ 已解压, 跳过")
        return True
    
    # 分卷文件列表
    parts = sorted([f for f in os.listdir(gen_dir) 
                   if f.startswith(prefix) and '.z' in f and f.split('.z')[-1].isdigit()],
                  key=lambda x: int(x.split('.z')[-1]))
    zip_name = f"{prefix}.zip"
    all_files = [os.path.join(gen_dir, p) for p in parts] + [os.path.join(gen_dir, zip_name)]
    
    total_gb = sum(os.path.getsize(f) for f in all_files) / (1024**3)
    print(f"  分卷: {len(parts)} 个, 共 {total_gb:.1f}GB")
    print(f"  扫描本地文件头, 提取 val/ai/*.png ...")
    
    os.makedirs(val_ai, exist_ok=True)
    t0 = time.time()
    
    count = 0
    skipped = 0
    buf = b''  # 跨文件缓冲区
    overlap = 65536
    
    for file_path in all_files:
        fsize = os.path.getsize(file_path)
        fname = os.path.basename(file_path)
        print(f"    扫描 {fname} ({fsize/(1024**3):.1f}GB)...")
        
        with open(file_path, 'rb') as f:
            # 保留上一个文件的尾巴以查找跨边界签名
            read_buf = buf[-overlap:] if buf else b''
            
            while True:
                chunk = f.read(16*1024*1024)  # 16MB
                if not chunk:
                    break
                read_buf += chunk
                
                # 在 read_buf 中扫描 PK\x03\x04
                pos = 0
                while pos < len(read_buf) - 4:
                    if read_buf[pos:pos+4] != b'PK\x03\x04':
                        pos += 1
                        continue
                    
                    # 找到本地文件头
                    if pos + 30 > len(read_buf):
                        break  # 数据不够, 等下一块
                    
                    name_len = struct.unpack_from('<H', read_buf, pos + 26)[0]
                    extra_len = struct.unpack_from('<H', read_buf, pos + 28)[0]
                    method = struct.unpack_from('<H', read_buf, pos + 8)[0]
                    comp_size = struct.unpack_from('<I', read_buf, pos + 18)[0]
                    
                    hdr_end = pos + 30 + name_len + extra_len
                    
                    if hdr_end > len(read_buf):
                        break
                    
                    filename = read_buf[pos+30:pos+30+name_len].decode('latin-1', errors='replace')
                    
                    # 数据区
                    data_start = hdr_end
                    data_end = data_start + comp_size
                    
                    if data_end > len(read_buf):
                        # 数据跨边界到下一块
                        extra_needed = data_end - len(read_buf)
                        more = f.read(extra_needed)
                        read_buf += more
                    
                    if data_end <= len(read_buf):
                        raw_data = read_buf[data_start:data_end]
                        
                        # 只提取 val/ai/*.png
                        if '/val/ai/' in filename and filename.endswith('.png'):
                            out_name = os.path.basename(filename)
                            out_path = os.path.join(val_ai, out_name)
                            
                            try:
                                if method == 0:
                                    with open(out_path, 'wb') as out:
                                        out.write(raw_data)
                                elif method == 8:
                                    decompressed = zlib.decompress(raw_data, -zlib.MAX_WBITS)
                                    with open(out_path, 'wb') as out:
                                        out.write(decompressed)
                                count += 1
                            except Exception:
                                skipped += 1
                    
                    # 跳到下一个文件头
                    pos = data_end
                    
                    if count % 500 == 0 and count > 0:
                        elapsed = time.time() - t0
                        rate = count / elapsed
                        print(f"\r      ✅ {count} 张 ({rate:.0f}/s)...", end='', flush=True)
        
        # 保存尾部数据用于跨文件扫描
        with open(file_path, 'rb') as f:
            f.seek(max(0, fsize - overlap))
            buf = f.read()
    
    elapsed = time.time() - t0
    print(f"\r      ✅ {count} 张, {skipped} 跳过 ({elapsed:.0f}s)")
    
    if count > 0:
        nat = os.path.join(gen_dir, "val", "nature")
        if os.path.isdir(COCO_VAL):
            if os.path.islink(nat):
                os.unlink(nat)
            os.symlink(COCO_VAL, nat)
    
    return count > 0


def main():
    print("=" * 50)
    print("  GenImage 扫描解压器 v5")
    print("  顺序扫描 PK\\x03\\x04, 绕过中央目录限制")
    print("=" * 50)
    
    for name, gen_dir, prefix in GENERATORS:
        full_dir = os.path.join(GENIMAGE_DIR, gen_dir)
        scan_and_extract(name, full_dir, prefix)
    
    print(f"\n{'='*50}")
    print("  汇总:")
    print(f"{'='*50}")
    for name, gen_dir, prefix in GENERATORS:
        val_ai = os.path.join(GENIMAGE_DIR, gen_dir, "val", "ai")
        if os.path.isdir(val_ai):
            count = len([f for f in os.listdir(val_ai) if f.endswith('.png')])
            print(f"  {'✅' if count > 0 else '❌'} {name}: {count} 张")
        else:
            print(f"  ❌ {name}: 未解压")


if __name__ == '__main__':
    main()
