#!/bin/bash
# GenImage 数据集下载脚本
# 来源: https://github.com/GenImage-Dataset/GenImage
# 大小: ~270GB (8 个生成器, 1.35M 图像)
#
# 使用方式:
#   方式 1: 从 Google Drive 下载 (推荐)
#   方式 2: 从百度网盘下载 (国内用户)
#   方式 3: 手动下载 (浏览器)

set -e

BASE_DIR="/media/oyp/数据/Projects/DuetGuard/CrossGuard/data/GenImage"
mkdir -p "$BASE_DIR"
cd "$BASE_DIR"

echo "=============================================="
echo " GenImage 数据集下载"
echo " 下载到: $BASE_DIR"
echo " 需要空间: ~270GB"
echo "=============================================="
echo ""

# ── 方式 1: Google Drive ──
echo "请选择下载方式:"
echo "  1) Google Drive (需要 gdown, 国际网络)"
echo "  2) 百度网盘 (国内用户)"
echo "  3) 浏览器手动下载 (通用)"
read -p "选择 [1/2/3]: " choice

case $choice in
    1)
        echo ""
        echo "正在从 Google Drive 下载..."
        echo "链接: https://drive.google.com/drive/folders/1jGt10bwTbhEZuGXLyvrCuxOI0cBqQ1FS"
        echo ""
        
        # 检查 gdown
        if python3 -c "import gdown" 2>/dev/null; then
            echo "gdown 已安装"
        else
            echo "正在安装 gdown..."
            pip install gdown --user || pip install gdown
        fi
        
        # Google Drive 文件夹 ID
        FOLDER_ID="1jGt10bwTbhEZuGXLyvrCuxOI0cBqQ1FS"
        
        echo "正在下载 GenImage 数据集..."
        echo "注意: 总大小 ~270GB, 请确保网络稳定"
        read -p "按 Enter 开始下载 (或 Ctrl+C 取消)..."
        
        gdown --folder "https://drive.google.com/drive/folders/$FOLDER_ID" -O "$BASE_DIR" --remaining-ok
        ;;
        
    2)
        echo ""
        echo "百度网盘下载:"
        echo "  链接: https://pan.baidu.com/s/1i0OFqYN5i6oFAxeK6bIwRQ"
        echo "  提取码: ztf1"
        echo ""
        echo "请用浏览器打开上述链接，手动下载。"
        echo "下载后解压到: $BASE_DIR"
        echo ""
        echo "推荐目录结构:"
        echo "  $BASE_DIR/Midjourney/train/{ai,nature}/"
        echo "  $BASE_DIR/Midjourney/val/{ai,nature}/"
        echo "  $BASE_DIR/SD_V1.4/train/{ai,nature}/"
        echo "  ... (8 个生成器)"
        ;;
        
    3)
        echo ""
        echo "浏览器手动下载:"
        echo "  1. 打开 https://drive.google.com/drive/folders/1jGt10bwTbhEZuGXLyvrCuxOI0cBqQ1FS"
        echo "  2. 选择需要的生成器文件夹下载"
        echo "  3. 解压到: $BASE_DIR"
        echo ""
        echo "推荐目录结构:"
        echo "  $BASE_DIR/Midjourney/train/{ai,nature}/"
        echo "  $BASE_DIR/Midjourney/val/{ai,nature}/"
        echo "  $BASE_DIR/SD_V1.4/train/{ai,nature}/"
        echo "  ... (8 个生成器)"
        ;;
        
    *)
        echo "无效选择，退出"
        exit 1
        ;;
esac

echo ""
echo "下载完成后，请检查目录结构:"
echo "  ls $BASE_DIR"
echo ""
echo "然后运行 python run_all.py --phase FULL 开始完整训练"
