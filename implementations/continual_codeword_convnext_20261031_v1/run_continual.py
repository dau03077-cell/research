"""Explicit server entry point; invoking --help never starts any experiment."""
import argparse
import json
import sys
import time
import unittest
from pathlib import Path
from method.common import (M0_SHA, SOURCE, require, sha, read, write, reserve, source_record, environment, seed_all)


def runtime_tests(output):
    # Dependency/import errors are FAILURES, not skipped successful validation.
    from tests import test_runtime
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_runtime)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    seed_all(314159)
    record = dict(passed=result.wasSuccessful() and not result.skipped, tests_run=result.testsRun,
                  skipped=len(result.skipped), failures=len(result.failures), errors=len(result.errors),
                  source=source_record(), scope='CPU synthetic tensors only; no real trigger/model training or experiment image files')
    record['environment'] = environment('cpu')
    write(output, record)
    require(record['passed'], 'Runtime tests failed; real experiment prohibited')


def preflight(project, device, tests, output, m0_path=None, architecture=None):
    import torch
    from method.data import cifar_directory
    from method.core import load_model
    project = Path(project).resolve()
    record = read(tests)
    require(record['passed'] and record['skipped'] == 0 and record['source'] == source_record(), 'Run matching CPU tests first')
    require(not Path(output).exists(), 'Preflight refuses overwrite')
    seed_all(314159)
    for key in ('python','torch','torchvision','numpy','pillow','cuda'):
        require(record['environment'][key] == environment('cpu')[key], 'Runtime test environment differs: ' + key)
    require(device == 'cuda' and torch.cuda.is_available(), 'AutoDL CUDA required')
    m0 = Path(m0_path or (project / 'checkpoint/model_nowm_smoke.t7')).resolve()
    require(m0.is_file(), 'M0 checkpoint not found: %s' % m0)
    m0_sha = sha(m0)
    if M0_SHA is not None:
        require(m0_sha == M0_SHA, 'Original M0 SHA256 mismatch')
    directory, inputs = cifar_directory(project / 'data/cifar-10-python/cifar-10-python')
    inputs[str(m0)] = m0_sha
    model, metadata = load_model(m0, 'cpu', architecture=architecture)
    detected = metadata['architecture']
    require(model.linear.out_features == 10, 'Classifier must expose 10 classes')
    require(model.linear.in_features == (768 if detected == 'convnext_t_cifar' else 512),
            'Unexpected feature dimension for %s: %d' % (detected, model.linear.in_features))
    write(output, dict(passed=True, project=str(project), m0=str(m0), m0_sha256=m0_sha,
                       architecture=detected, feature_dim=model.linear.in_features,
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
    parser.add_argument('--stage', type=int)
    parser.add_argument('--m0', help='M0 checkpoint; defaults to checkpoint/model_nowm_smoke.t7')
    parser.add_argument('--architecture', choices=('convnext_t_cifar', 'preact_resnet18'),
                        help='required: the M0 architecture is verified, never guessed')
    args = parser.parse_args()
    if args.command == 'test':
        require(args.output is not None and not Path(args.output).exists(), 'Fresh --output runtime record required')
        return runtime_tests(args.output)
    if args.command == 'preflight':
        require(args.tests and args.output, '--tests and --output required')
        require(args.architecture, '--architecture required so the M0 is verified, not guessed')
        return preflight(args.project, args.device, args.tests, args.output,
                         m0_path=args.m0, architecture=args.architecture)
    from method import pipeline
    require(args.run, '--run required')
    if args.command == 'init':
        require(args.config and args.tests and args.preflight, '--config --tests --preflight required')
        return pipeline.init_run(args.run, args.config, args.project, args.device, args.tests,
                                 args.preflight, args.prerequisite, architecture=args.architecture)
    if args.command in ('prepare','materialize','train','evaluate'):
        require(args.stage is not None, '--stage required')
        return {'prepare': pipeline.prepare_trigger, 'materialize': pipeline.materialize,
                'train': pipeline.train_stage, 'evaluate': pipeline.evaluate}[args.command](args.run,args.stage,args.device)
    return {'references': pipeline.references, 'all': pipeline.all_stages, 'finish': pipeline.finish_chain}[args.command](args.run,args.device)


if __name__ == '__main__':
    main()
