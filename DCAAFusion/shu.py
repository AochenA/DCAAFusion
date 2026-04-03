import os

def count_images_in_folder(folder_path, image_extensions=None):
    """
    统计文件夹中图片的数量

    :param folder_path: 文件夹路径
    :param image_extensions: 图片扩展名列表（默认支持常见图片格式）
    :return: 图片数量
    """
    if image_extensions is None:
        # 默认支持的图片格式
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.gif', '.tiff', '.webp']

    # 初始化计数器
    image_count = 0

    # 遍历文件夹中的文件
    for root, _, files in os.walk(folder_path):
        for file in files:
            # 检查文件扩展名是否在指定的图片格式列表中
            if os.path.splitext(file)[1].lower() in image_extensions:
                image_count += 1

    return image_count

# 示例使用
folder_path = "/root/lanyun-tmp/DRMF/data/LLVIP/train/vi_en"  # 替换为你的文件夹路径
image_count = count_images_in_folder(folder_path)
print(f"文件夹中包含的图片数量：{image_count}")
