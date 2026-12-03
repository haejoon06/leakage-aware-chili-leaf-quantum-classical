from pathlib import Path
import argparse, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from chili_jacost.reviewer_experiments import ReviewerExperimentPipeline

parser = argparse.ArgumentParser()
parser.add_argument('--stage', default='all', choices=['audit','features','matched_dev','matched_final','quantum_extra','leakage','report','notebook','package','all'])
parser.add_argument('--resume', action='store_true')
args = parser.parse_args()
ReviewerExperimentPipeline(ROOT, ROOT/'configs/ijesty_reviewer_experiments.yaml', resume=args.resume).run(args.stage)
