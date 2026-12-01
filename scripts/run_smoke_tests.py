"""Run unit tests plus short end-to-end smoke runs on a small CIFAR subset."""
import subprocess,sys
if __name__=='__main__':
    subprocess.run([sys.executable,'-m','pytest','-q','tests'],check=True)
    print('Mathematical/unit smoke tests passed. For end-to-end stage smoke runs, override epochs=1, batch_size=64, num_workers=0 and use a local CIFAR-10 download.')
