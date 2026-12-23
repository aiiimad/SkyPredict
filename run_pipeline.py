import argparse, warnings
from threadpoolctl import threadpool_limits
from src.train import train

if __name__=='__main__':
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--fast',action='store_true')
    group.add_argument('--full',action='store_true')
    args = parser.parse_args()
    warnings.filterwarnings('ignore',message='X does not have valid feature names')
    with threadpool_limits(3):
        train(args.full)
        from src.evaluate import finish
        finish()

