"""데이터 준비(처음 한 번만). DIV2K 학습 100장·검증 10장, Set5, Set14를 Drive에 저장한다.
Colab: python prepare_data.py --drive /content/drive/MyDrive/SR_project/data"""
import argparse
import os
import shutil
import subprocess
import zipfile

DIV2K = 'http://data.vision.ee.ethz.ch/cvl/DIV2K/'
SET5 = ['baby', 'bird', 'butterfly', 'head', 'woman']
SET14 = ['baboon', 'barbara', 'bridge', 'coastguard', 'comic', 'face', 'flowers', 'foreman',
         'lenna', 'man', 'monarch', 'pepper', 'ppt3', 'zebra']


def extract(zip_path, inner, names, dst):
    os.makedirs(dst, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        for n in names:
            with z.open(f'{inner}/{n}') as src, open(os.path.join(dst, n), 'wb') as out:
                shutil.copyfileobj(src, out)
    print(f'[ok] {dst}: {len(os.listdir(dst))}장')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--drive', default='/content/drive/MyDrive/SR_project/data')
    p.add_argument('--tmp', default='/content/tmp')
    a = p.parse_args()
    os.makedirs(a.tmp, exist_ok=True)
    for zname in ('DIV2K_train_HR.zip', 'DIV2K_valid_HR.zip'):
        zp = os.path.join(a.tmp, zname)
        if not os.path.exists(zp):
            subprocess.run(['wget', '-q', '--show-progress', '-c', DIV2K + zname, '-O', zp], check=True)
    extract(f'{a.tmp}/DIV2K_train_HR.zip', 'DIV2K_train_HR',
            [f'{i:04d}.png' for i in range(1, 101)], f'{a.drive}/DIV2K_train100')
    extract(f'{a.tmp}/DIV2K_valid_HR.zip', 'DIV2K_valid_HR',
            [f'{i:04d}.png' for i in range(801, 811)], f'{a.drive}/DIV2K_val10')

    repo = os.path.join(a.tmp, 'SelfExSR')   # Set5/Set14 표준 HR 영상 사본
    if not os.path.exists(repo):
        subprocess.run(['git', 'clone', '--depth', '1', '--filter=blob:none', '--sparse',
                        'https://github.com/jbhuang0604/SelfExSR.git', repo], check=True)
        subprocess.run(['git', '-C', repo, 'sparse-checkout', 'set',
                        'data/Set5/image_SRF_4', 'data/Set14/image_SRF_4'], check=True)
    for set_, names in (('Set5', SET5), ('Set14', SET14)):
        dst = f'{a.drive}/{set_}'
        os.makedirs(dst, exist_ok=True)
        for i, n in enumerate(names, 1):
            shutil.copy(f'{repo}/data/{set_}/image_SRF_4/img_{i:03d}_SRF_4_HR.png', f'{dst}/{n}.png')
        print(f'[ok] {dst}: {len(os.listdir(dst))}장')


if __name__ == '__main__':
    main()
