#!/bin/bash
# GenImage 一键解压 v2 — 全程在数据盘操作，不吃系统盘
# 用法: bash unzip_genimage.sh

set -e

GENIMAGE_DIR="/media/oyp/数据/Projects/DuetGuard/CrossGuard/data/GenImage"
COCO_VAL_DIR="/media/oyp/数据/Projects/DuetGuard/data/coco/val2017"
TMP_DIR="$GENIMAGE_DIR/tmp"  # ← 关键: 在数据盘上操作, 不在 /tmp

mkdir -p "$TMP_DIR"

echo "============================================"
echo " GenImage 一键解压 v2 (数据盘操作)"
echo " 临时目录: $TMP_DIR  (数据盘, 空间充足)"
echo "============================================"
echo ""

# 定义生成器列表
GENERATORS=(
    "BigGAN:BigGAN:imagenet_ai_0419_biggan"
    "stable_diffusion_v1_4:stable_diffusion_v_1_4:imagenet_ai_0419_sdv4"
    "Midjourney:Midjourney:imagenet_midjourney"
    "ADM:ADM:imagenet_ai_0508_adm"
)

for entry in "${GENERATORS[@]}"; do
    IFS=':' read -r name dir prefix <<< "$entry"
    WORKDIR="$GENIMAGE_DIR/$dir"
    
    echo ""
    echo "================================================"
    echo " 开始处理: $name"
    echo "================================================"
    
    # 检查目录
    [ ! -d "$WORKDIR" ] && { echo "  ❌ 目录 $WORKDIR 不存在, 跳过"; continue; }
    
    # 检查是否已解压
    if [ -d "$WORKDIR/val/ai" ] && [ "$(ls "$WORKDIR/val/ai" 2>/dev/null | wc -l)" -gt 100 ]; then
        echo "  ✅ 已解压 ($(ls "$WORKDIR/val/ai" | wc -l) 张), 跳过"
        continue
    fi
    
    # 创建输出目录
    mkdir -p "$WORKDIR/val/ai"
    
    # 查找分卷
    PARTS=$(ls "$WORKDIR/${prefix}.z"[0-9]* 2>/dev/null | sort)
    ZIPFILE="$WORKDIR/${prefix}.zip"
    
    [ -z "$PARTS" ] && [ ! -f "$ZIPFILE" ] && { echo "  ❌ 无分卷文件, 跳过"; continue; }
    
    echo "  分卷数: $(echo "$PARTS" | wc -l)"
    
    # ---- 合并分卷到数据盘 ----
    COMBINED="$TMP_DIR/${name}.zip"
    rm -f "$COMBINED"
    
    echo "  合并分卷 (到数据盘)..."
    for part in $PARTS "$ZIPFILE"; do
        # 跳过 .zip 重复 (当 .zip 也在 PARTS 中时)
        [ "$part" = "$ZIPFILE" ] && [ -f "$COMBINED" ] && continue
        echo -n "    $(basename $part) ... "
        dd if="$part" of="$COMBINED" bs=4M oflag=append conv=notrunc status=none 2>/dev/null
        echo "ok"
    done
    
    COMBINED_SIZE=$(du -h "$COMBINED" | cut -f1)
    echo "  合并完成: $COMBINED_SIZE"
    
    # ---- 直接解压到目标目录 ----
    echo "  解压到 $WORKDIR/val/ai/ ..."
    echo "  (不要中途 Ctrl+C, 等它完成)"
    
    # 用 -j (junk paths) 直接把文件解压到目标目录, 不保留目录结构
    unzip -j -o "$COMBINED" "*/val/ai/*.png" -d "$WORKDIR/val/ai/" 2>&1 | \
        awk 'NR % 1000 == 0 {printf "\r    已解压 %d 个文件...", NR} END {print ""}'
    
    # 统计结果
    AI_COUNT=$(ls "$WORKDIR/val/ai/"*.png 2>/dev/null | wc -l)
    
    if [ "$AI_COUNT" -gt 0 ]; then
        echo "  ✅ 成功解压 $AI_COUNT 张 AI 图"
        
        # 创建 COCO 符号链接
        [ -d "$COCO_VAL_DIR" ] && ln -sfn "$COCO_VAL_DIR" "$WORKDIR/val/nature"
        echo "   nature -> COCO val2017"
    else
        echo "  ⚠️  val/ai 为空! 尝试解压全部文件..."
        # 如果 val/ai 为空, 解压全部再手动整理
        unzip -o "$COMBINED" -d "$TMP_DIR/${name}_all/" 2>&1 | tail -1
        
        # 找内层目录
        INNER=$(ls -d "$TMP_DIR/${name}_all"/imagenet_ai_* 2>/dev/null | head -1)
        if [ -n "$INNER" ] && [ -d "$INNER/val/ai" ]; then
            mv "$INNER/val/ai/"*.png "$WORKDIR/val/ai/" 2>/dev/null
            AI_COUNT=$(ls "$WORKDIR/val/ai/"*.png 2>/dev/null | wc -l)
            echo "  ✅ 整理后: $AI_COUNT 张"
            [ -d "$COCO_VAL_DIR" ] && ln -sfn "$COCO_VAL_DIR" "$WORKDIR/val/nature"
        fi
        rm -rf "$TMP_DIR/${name}_all"
    fi
    
    # ---- 清理 ----
    echo "  清理临时文件..."
    rm -f "$COMBINED"
    
    echo "  ✅ $name 处理完成!"
    echo ""
done

# ---- 汇总 ----
echo ""
echo "============================================"
echo " 全部处理完成! 最终结果:"
echo "============================================"
for entry in "${GENERATORS[@]}"; do
    IFS=':' read -r name dir prefix <<< "$entry"
    AI_COUNT=$(ls "$GENIMAGE_DIR/$dir/val/ai/"*.png 2>/dev/null | wc -l)
    if [ "$AI_COUNT" -gt 0 ]; then
        echo "  ✅ $name: $AI_COUNT 张"
    else
        echo "  ❌ $name: 空 (需检查)"
    fi
done

# 清理临时目录
rm -rf "$TMP_DIR"

echo ""
echo "解压完成! 运行以下命令评估:"
echo "  conda activate apjf"
echo "  cd /media/oyp/数据/Projects/DuetGuard/CrossGuard/code"
echo "  python run_all.py --phase P3 --skip-training"
echo ""
