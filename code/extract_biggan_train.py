#!/usr/bin/env python3
"""
BigGAN 训练集提取器 — 用 Python 顺序扫描 PK\x03\x04 本地文件头
不依赖中央目录、不依赖 unzip、不合并分卷
"""
import os, struct, zlib, time

GEN_DIR = "/media/oyp/数据/Projects/DuetGuard/TriSigGuard/data/GenImage/stable_diffusion_v_1_4"
PREFIX = "imagenet_ai_0419_sdv4-003"
VAL_AI = os.path.join(GEN_DIR, "train", "ai")

def extract_tarin():
    print("=" * 50)
    print("  BigGAN train/ai 提取")
    print("=" * 50)
    
    # 已解压跳过
    if os.path.isdir(VAL_AI):
        existing = [f for f in os.listdir(VAL_AI) if f.endswith('.png')]
        if len(existing) > 100:
            print(f"  已解压 {len(existing)} 张")
            return True
    
    # 分卷文件
    parts = sorted([f for f in os.listdir(GEN_DIR) 
                   if f.startswith(PREFIX) and '.z' in f and f.split('.z')[-1].isdigit()],
                  key=lambda x: int(x.split('.z')[-1]))
    zip_name = f"{PREFIX}.zip"
    all_files = [os.path.join(GEN_DIR, p) for p in parts] + [os.path.join(GEN_DIR, zip_name)]
    
    print(f"  分卷: {len(parts)} 个, 顺序扫描中...")
    os.makedirs(VAL_AI, exist_ok=True)
    
    count = 0
    t0 = time.time()
    total_size = sum(os.path.getsize(f) for f in all_files)
    processed = 0
    
    # 逐文件扫描
    leftover = b''  # 跨文件残留
    sig = b'PK\x03\x04'
    
    for file_path in all_files:
        fsize = os.path.getsize(file_path)
        fname = os.path.basename(file_path)
        
        with open(file_path, 'rb') as f:
            buf = leftover
            leftover = b''
            
            while True:
                chunk = f.read(4*1024*1024)  # 4MB
                if not chunk:
                    break
                buf += chunk
                
                # 扫描 PK\x03\x04
                pos = 0
                while pos < len(buf) - 4:
                    if buf[pos:pos+4] != sig:
                        pos += 1
                        continue
                    
                    # 本地文件头
                    if pos + 30 > len(buf):
                        break
                    
                    name_len = struct.unpack_from('<H', buf, pos + 26)[0]
                    extra_len = struct.unpack_from('<H', buf, pos + 28)[0]
                    method = struct.unpack_from('<H', buf, pos + 8)[0]
                    comp_size = struct.unpack_from('<I', buf, pos + 18)[0]
                    
                    hdr_end = pos + 30 + name_len + extra_len
                    data_end = hdr_end + comp_size
                    
                    if data_end > len(buf):
                        # 数据不足, 等下一块
                        break
                    
                    # 提取文件名
                    try:
                        filename = buf[pos+30:pos+30+name_len].decode('latin-1')
                    except:
                        pos = data_end
                        continue
                    
                    # 只取 train/ai/*.png
                    if '/train/ai/' in filename and filename.endswith('.png'):
                        raw = buf[hdr_end:data_end]
                        out_name = os.path.basename(filename)
                        out_path = os.path.join(VAL_AI, out_name)
                        
                        try:
                            if not os.path.exists(out_path):
                                if method == 0:
                                    with open(out_path, 'wb') as f_out:
                                        f_out.write(raw)
                                elif method == 8:
                                    decompressed = zlib.decompress(raw, -zlib.MAX_WBITS)
                                    with open(out_path, 'wb') as f_out:
                                        f_out.write(decompressed)
                                count += 1
                            else:
                                pass  # 已存在
                            
                            if count % 1000 == 0:
                                elapsed = time.time() - t0
                                rate = count / max(elapsed, 1)
                                eta = (162001 - count) / max(rate, 1)
                                print(f"\r    {count}/162K ({rate:.0f}/s, ETA {eta:.0f}s)", end='', flush=True)
                        except:
                            pass  # 跳过损坏
                    
                    pos = data_end
                
                # 保留尾部用于跨块扫描
                if len(buf) > 65536:
                    buf = buf[-65536:]
            
            processed += fsize
    
    elapsed = time.time() - t0
    print(f"\n    ✅ 提取 {count} 张 ({elapsed:.0f}s)")
    return count > 0


if __name__ == '__main__':
    extract_tarin()
