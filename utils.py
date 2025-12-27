import os
import numpy as np
import h5py
import cv2


def load_data_from_h5(path='./cats'):
    train_file = os.path.join(path, 'train_catvnoncat.h5')
    test_file = os.path.join(path, 'test_catvnoncat.h5')

    # 读取训练集数据
    with h5py.File(train_file, "r") as train_dataset:
        train_set_x = train_dataset['train_set_x'][:] / 255.0  # 正常化
        train_set_y = train_dataset['train_set_y'][:]

    # 读取测试集数据和类标签
    with h5py.File(test_file, "r") as test_dataset:
        test_set_x = test_dataset['test_set_x'][:] / 255.0  # 正常化
        test_set_y = test_dataset['test_set_y'][:]
        classes = np.array(test_dataset["list_classes"][:])  # 一次性读取类标签

    train_data = list(zip(train_set_x, train_set_y))
    test_data = list(zip(test_set_x, test_set_y))

    print(f'Shape of Train Set: x--{train_set_x.shape}  y--{train_set_y.shape}')
    print(f'Shape of Test Set: x--{test_set_x.shape}  y--{test_set_y.shape}')
    print("Classes:", classes)

    return train_data, test_data, classes


def ensure_folder_exists(folder_path):
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)


def save_images(train_data, test_data, classes):
    # 创建训练集图像文件夹
    ensure_folder_exists('./datasets/cats-images/train/0/')
    ensure_folder_exists('./datasets/cats-images/train/1/')
    for i, (img_data, label) in enumerate(train_data):
        img = (img_data * 255).astype(np.uint8)
        img = cv2.cvtColor(img.reshape(64, 64, 3), cv2.COLOR_RGB2BGR)  # RGB转BGR
        label_folder = './datasets/cats-images/train/0/' if label == 0 else './datasets/cats-images/train/1/'
        cv2.imwrite(f'{label_folder}{i}.png', img)

    # 创建测试集图像文件夹
    ensure_folder_exists('./datasets/cats-images/test/0/')
    ensure_folder_exists('./datasets/cats-images/test/1/')
    for i, (img_data, label) in enumerate(test_data):
        img = (img_data * 255).astype(np.uint8)
        img = cv2.cvtColor(img.reshape(64, 64, 3), cv2.COLOR_RGB2BGR)  # RGB转BGR
        label_folder = './datasets/cats-images/test/0/' if label == 0 else './datasets/cats-images/test/1/'
        cv2.imwrite(f'{label_folder}{i}.png', img)

    # 保存类标签文件
    with open('./datasets/cats-images/classes.txt', 'w') as f:
        f.write(str([c.decode('utf-8') for c in classes]))  # 解码字节数据


if __name__ == '__main__':
    # 加载数据
    train_data, test_data, classes = load_data_from_h5(path='./cats')

    # 如果数据加载成功，则保存图像
    if train_data is not None and test_data is not None:
        save_images(train_data, test_data, classes)


"""
Epoch [1/10], Train Loss: 0.4885, Test Loss: 0.1425, Test Accuracy: 0.9800
Epoch [2/10], Train Loss: 0.1115, Test Loss: 0.8038, Test Accuracy: 0.8000
Epoch [3/10], Train Loss: 0.1042, Test Loss: 0.7819, Test Accuracy: 0.8000
Epoch [4/10], Train Loss: 0.2715, Test Loss: 1.5239, Test Accuracy: 0.6800
Epoch [5/10], Train Loss: 0.1080, Test Loss: 6.5711, Test Accuracy: 0.4800
Epoch [6/10], Train Loss: 0.1228, Test Loss: 8.1342, Test Accuracy: 0.3400
Epoch [7/10], Train Loss: 0.1612, Test Loss: 5.7329, Test Accuracy: 0.4400
Epoch [8/10], Train Loss: 0.1526, Test Loss: 2.8960, Test Accuracy: 0.5200
Epoch [9/10], Train Loss: 0.0635, Test Loss: 0.4106, Test Accuracy: 0.8800
Epoch [10/10], Train Loss: 0.0329, Test Loss: 0.6390, Test Accuracy: 0.8400
"""