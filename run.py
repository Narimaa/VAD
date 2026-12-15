"""Entry point: python run.py --dataset ped2 --root Datasets/UCSDped2"""
from config import Config, parse_config
from experiment import Experiment


def main(argv=None):
    cfg = Config.from_args(parse_config(argv))
    Experiment(cfg).run()


if __name__ == "__main__":
    main()
