import numpy as np
import os

dirs = [
    r'D:\质量评估\数据\skeleton\FitnessAQA\Squat	rain',
    r'D:\质量评估\数据\skeleton\FitnessAQA\Squat\valid',
    r'D:\质量评估\数据\skeleton\FitnessAQA\Squat	est',
]

for d in dirs:
    if not os.path.exists(d):
        print(f'不存在: {d}')
        continue
    files = [f for f in os.listdir(d) if f.endswith('.npy')]
    print(f'{d}  -> {len(files)} 个文件，前5个: {files[:5]}')
    if files:
        arr = np.load(os.path.join(d, files[0]))
        print(f'  shape={arr.shape}  dtype={arr.dtype}  min={arr.min():.3f}  max={arr.max():.3f}')

