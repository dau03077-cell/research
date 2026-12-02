"""Explicit server entry point; invoking --help never starts any experiment."""
import argparse
import json
import sys
import time
import unittest
from pathlib import Path
from method.common import (SOURCE, require, sha, read, write, reserve, source_record, environment, seed_all)


def runtime_tests(output):
    # Dependency/import errors are FAILURES, not skipped successful validation.
    suite = unittest.defaultTestLoader.discover(str(SOURCE/'tests'), pattern='test_*.py', top_level_dir=str(SOURCE))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    seed_all(314159)
    record = dict(passed=result.wasSuccessful() and not result.skipped, tests_run=result.testsRun,
                  skipped=len(result.skipped), failures=len(result.failures), errors=len(result.errors),
                  source=source_record(), scope='CPU synthetic tensors only; no real trigger/model training or experiment image files')
    record['environment'] = environment('cpu')
    write(output, record)
    require(record['passed'], 'Runtime tests failed; real experiment prohibited')


def preflight(project, device, tests, output, m0_contract):
    import torch
    from method.data import cifar_directory
    from method.core import load_model
    from method.m0 import validate_m0
    project = Path(project).resolve()
    record = read(tests)
    require(record['passed'] and record['skipped'] == 0 and record['source'] == source_record(), 'Run matching CPU tests first')
    require(not Path(output).exists(), 'Preflight refuses overwrite')
    seed_all(314159)
    for key in ('python','torch','torchvision','numpy','pillow','cuda'):
        require(record['environment'][key] == environment('cpu')[key], 'Runtime test environment differs: ' + key)
    m0_record = validate_m0(m0_contract)
    require(device == 'cuda' and torch.cuda.is_available(), 'AutoDL CUDA required')
    m0 = Path(m0_record['checkpoint'])
    directory, inputs = cifar_directory(project / 'data/cifar-10-python/cifar-10-python')
    inputs.update(m0_record['inputs'])
    model, _ = load_model(m0, 'cpu')
    require(model.classifier.in_features == 4096 and model.classifier.out_features == 10, 'Expected exact ext3200 AlexNet classifier')
    write(output, dict(passed=True, project=str(project), m0=str(m0), m0_sha256=m0_record['checkpoint_sha256'],m0_contract=m0_record,
                       cifar_directory=str(directory), inputs=inputs, source=source_record(), environment=environment(device),
                       runtime_tests_sha256=sha(tests), no_model_forward=True,
                       no_experimental_images_generated=True, effectiveness_not_validated=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['test', 'preflight', 'init', 'references', 'prepare', 'materialize', 'train', 'evaluate', 'all', 'finish'])
    parser.add_argument('--project', default='/root/autodl-tmp/WatermarkNN')
    parser.add_argument('--device', default='cuda', choices=['cuda', 'cpu'])
    parser.add_argument('--output')
    parser.add_argument('--tests')
    parser.add_argument('--preflight')
    parser.add_argument('--run')
    parser.add_argument('--config')
    parser.add_argument('--prerequisite')
    parser.add_argument('--m0-contract', default=str(SOURCE/'M0_CONTRACT_BLOCKED.json'))
    parser.add_argument('--stage', type=int)
    args = parser.parse_args()
    if args.command == 'test':
        require(args.output is not None and not Path(args.output).exists(), 'Fresh --output runtime record required')
        return runtime_tests(args.output)
    if args.command == 'preflight':
        require(args.tests and args.output, '--tests and --output required')
        return preflight(args.project, args.device, args.tests, args.output, args.m0_contract)
    from method import pipeline
    require(args.run, '--run required')
    if args.command == 'init':
        require(args.config and args.tests and args.preflight, '--config --tests --preflight required')
        return pipeline.init_run(args.run, args.config, args.project, args.device, args.tests, args.preflight, args.prerequisite)
    if args.command in ('prepare','materialize','train','evaluate'):
        require(args.stage is not None, '--stage required')
        return {'prepare': pipeline.prepare_trigger, 'materialize': pipeline.materialize,
                'train': pipeline.train_stage, 'evaluate': pipeline.evaluate}[args.command](args.run,args.stage,args.device)
    return {'references': pipeline.references, 'all': pipeline.all_stages, 'finish': pipeline.finish_chain}[args.command](args.run,args.device)


if __name__ == '__main__':
    main()
