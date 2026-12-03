"""Configuração e registro de execuções."""
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4
import argparse
import csv
import hashlib
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    with Path(path).open(encoding='utf-8') as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f'{path}: esperado objeto JSON')
    return value


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False,
                                    allow_nan=False) + '\n', encoding='utf-8')


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def resolve(value, base):
    return (base / Path(value).expanduser()).resolve()


def execution_dir(base):
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    path = base / f'{stamp}-{uuid4().hex[:10]}'
    path.mkdir(parents=True, exist_ok=False)
    return path


def resolve_config(path, output, checkpoints=None, device=None, case=None, preset=None):
    config = read(path)
    if preset and path != preset and 'weights' not in config:
        # Inherit just the original checkpoint selection for this plant/variant.
        material = config.get('material')
        variant = config.get('variant')
        original = preset
        if material in ('linear', 'brauer') and preset.stem in ('linear', 'brauer'):
            original = preset.with_name(f'{material}.json')
        elif variant in ('A_g1', 'A_g099', 'B_g099', 'B_g098'):
            system = original.name.split('_', 1)[0]
            candidate = original.with_name(f'{system}_{variant}_10_best.json')
            if candidate.is_file():
                original = candidate
        defaults = read(original)
        config['weights'] = defaults.get('weights', {})
        if 'case_weights' in defaults:
            config.setdefault('case_weights', defaults['case_weights'])
    if case is not None:
        if 'cases' not in config:
            raise ValueError('--case requer cases no JSON')
        case_path = resolve(config['cases'], path.parent)
        rows = json.loads(case_path.read_text(encoding='utf-8'))
        if isinstance(rows, dict):
            rows = rows.get('initials', rows.get('test'))
        if not isinstance(rows, list):
            raise ValueError(f'{case_path} não contém uma lista de casos')
        for index, row in enumerate(rows):
            ident = row.get('case', str(index)) if isinstance(row, dict) else str(index)
            if ident == case:
                if isinstance(row, dict):
                    config['initial'] = row.get('z0', row.get('x'))
                    if 'ref' in row:
                        config['reference'] = row['ref']
                else:
                    config['initial'] = row
                if 'measurement' in config:
                    config['measurement']['case_index'] = index
                config['case'] = case
                matching = config.get('case_weights', {}).get(case)
                if matching:
                    config.setdefault('weights', {}).update(matching)
                elif 'ocp-pinn' in config.get('weights', {}):
                    del config['weights']['ocp-pinn']
                break
        else:
            raise ValueError(f'Caso {case} ausente em {case_path}')
    for key in ('training_config', 'training_protocol', 'dataset', 'initial', 'reference', 'cases', 'initial_checkpoint'):
        if isinstance(config.get(key), str):
            config[key] = str(resolve(config[key], path.parent))
    if isinstance(config.get('training_config'), dict):
        config['training_config'] = {
            key: str(resolve(value, path.parent))
            for key, value in config['training_config'].items()
        }
    outputs = {}
    for key, explicit, default in [('output_dir', output, 'runs/results'),
                                   ('checkpoint_dir', checkpoints, 'runs/checkpoints')]:
        origin = Path.cwd() if explicit or key not in config else path.parent
        outputs[key] = resolve(explicit or config.get(key, default), origin)
        config[key] = str(outputs[key])
    config['device'] = device or config.get('device', 'cpu')
    if config['device'] == 'auto':
        if 'plant' in config or 'material' in config:
            import torch
            config['device'] = 'cuda:0' if torch.cuda.is_available() else 'cpu'
        else:
            config['device'] = 'cpu'
    return config, outputs


def select_weights(config, algorithm, explicit, config_path, catalog):
    if explicit:
        path = resolve(explicit, Path.cwd())
    else:
        value = config.get('weights', {}).get(algorithm)
        if value is None:
            return None, None
        if value in catalog:
            return catalog[value]['path'], catalog[value]
        path = resolve(value, config_path.parent)
    entry = next((row for row in catalog.values() if row['path'] == path), None)
    if entry is None:
        fingerprint = digest(path)
        entry = next((row for row in catalog.values() if row['sha256'] == fingerprint), None)
    return path, entry


def evaluate(backend, algorithm, config, path, entry, out):
    if path is None and algorithm not in ('ipopt', 'uncontrolled', 'riccati'):
        raise ValueError(f'{algorithm}: informe --weights ou pesos no preset')
    arrays, metrics = backend.evaluate(algorithm, config, path, config['device'], entry)
    np.savez_compressed(out / f'{algorithm}.npz', **arrays)
    return metrics


def copy_history(directory, out):
    histories = {}
    for name in ('training.json', 'training_metrics.json', 'history.json'):
        for path in sorted(directory.rglob(name)):
            histories[str(path.relative_to(directory))] = json.loads(path.read_text(encoding='utf-8'))
    for path in sorted(directory.rglob('validation.csv')):
        with path.open(newline='', encoding='utf-8') as stream:
            histories[str(path.relative_to(directory))] = list(csv.DictReader(stream))
    if histories:
        write(out / 'training_history.json', histories)


def run(cli, backend, experiment, methods, preset, catalog_path, argv):
    options(cli, None)
    cli.add_argument('--algorithm', choices=methods)
    cli.add_argument('--mode', default='eval', choices=('train', 'eval', 'train_eval'))
    cli.add_argument('--weights')
    cli.add_argument('--checkpoint-dir')
    cli.add_argument('--initialization', choices=('scratch', 'warm_start', 'resume'))
    cli.add_argument('--initial-checkpoint')
    args = cli.parse_args(argv)
    if args.mode == 'eval' and (args.initialization or args.initial_checkpoint):
        cli.error('Opções de inicialização são de treinamento')
    if args.weights and args.mode != 'eval':
        cli.error('--weights é uma opção de avaliação. Treinos começam com inicialização nova')
    try:
        if isinstance(preset, dict):
            preset = preset[args.algorithm or methods[0]]
        config_path = (args.config or preset).expanduser().resolve()
        config, outputs = resolve_config(config_path, args.output_dir, args.checkpoint_dir,
                                          args.device, args.case, preset)
        algorithm = args.algorithm or config.get('algorithm') or methods[0]
        if algorithm not in methods:
            raise ValueError(f'Algoritmo incompatível com o experimento: {algorithm}')
        if isinstance(config.get('training_config'), dict):
            config['training_config'] = config['training_config'].get(algorithm)
        config.update(experiment=experiment, algorithm=algorithm, mode=args.mode)
        out = execution_dir(outputs['output_dir'])
        metrics = {}
        try:
            if args.mode == 'eval':
                catalog = load_catalog(catalog_path)
                path, entry = select_weights(config, algorithm, args.weights, config_path, catalog)
            else:
                initialization = args.initialization or config.get('initialization', 'scratch')
                initial_source = (resolve(args.initial_checkpoint, Path.cwd()) if args.initial_checkpoint
                                  else config.get('initial_checkpoint'))
                if initialization not in ('scratch', 'warm_start', 'resume'):
                    raise ValueError('initialization: use scratch, warm_start ou resume')
                if (initialization == 'scratch') != (initial_source is None):
                    raise ValueError('warm_start e resume requerem initial_checkpoint; scratch usa inicialização nova')
                config['initialization'] = initialization
                if initial_source:
                    config['initial_checkpoint'] = str(initial_source)
                    config['initial_checkpoint_sha256'] = digest(initial_source)
                directory = execution_dir(outputs['checkpoint_dir'])
                config['checkpoint_run'] = str(directory)
                path = backend.train(algorithm, config, directory, config['device'])
                entry = None
                if not path.is_file():
                    raise ValueError(f'O treinamento não selecionou um checkpoint em {path}')
                metrics['training'] = {'checkpoint': str(path), 'sha256': digest(path)}
                copy_history(directory, out)
            config['selected_weights'] = str(path) if path else None
            if args.mode != 'train':
                metrics[algorithm] = evaluate(backend, algorithm, config, path, entry, out)
            from figuras_execucao import render
            render(out, out, config.get('plots', {}), metrics)
        except Exception as exc:
            metrics['failure'] = str(exc)
            raise
        finally:
            write(out / 'config.json', config)
            write(out / 'metrics.json', metrics)
    except (ValueError, TypeError, OSError, RuntimeError, KeyError, FloatingPointError, ImportError) as exc:
        cli.error(str(exc))
    print(out)


def compare(cli, backend, experiment, allowed, preset, catalog_path, argv):
    options(cli, preset)
    cli.add_argument('--compare', action='store_true', help=argparse.SUPPRESS)
    for method in sorted(set(allowed) - {'ipopt', 'uncontrolled', 'riccati'}):
        cli.add_argument(f'--{method}-weights')
    args = cli.parse_args(argv)
    try:
        config_path = args.config.expanduser().resolve()
        config, outputs = resolve_config(config_path, args.output_dir, device=args.device,
                                          case=args.case, preset=preset)
        methods = config['methods']
        if (not isinstance(methods, list) or not methods or
                any(method not in allowed for method in methods) or
                len(set(methods)) != len(methods)):
            raise ValueError('methods deve listar métodos distintos deste experimento')
        config.update(experiment=experiment, mode='compare', selected_weights={})
        catalog = load_catalog(catalog_path)
        out = execution_dir(outputs['output_dir'])
        metrics = {}
        for method in methods:
            try:
                override = getattr(args, method.replace('-', '_') + '_weights', None)
                path, entry = select_weights(config, method, override, config_path, catalog)
                config['selected_weights'][method] = str(path) if path else None
                metrics[method] = evaluate(backend, method, config, path, entry, out)
            except (ValueError, TypeError, RuntimeError, FloatingPointError, KeyError, OSError, ImportError) as exc:
                metrics[method] = {'failure': str(exc)}
                print(f'{method}: {exc}', file=sys.stderr)
        benchmark = 'riccati' if 'riccati' in allowed else 'ipopt'
        reference = metrics.get(benchmark, {}).get('J')
        floor = float(config.get('gap_floor', 1e-10))
        if floor <= 0:
            raise ValueError('gap_floor deve ser positivo')
        if reference is not None and abs(reference) > floor:
            for row in metrics.values():
                if 'J' in row:
                    row[f'relative_gap_{benchmark}'] = (row['J'] - reference) / abs(reference)
        else:
            metrics['reference_status'] = (f'{benchmark} indisponível' if reference is None
                                           else 'Denominador do gap próximo de zero')
        write(out / 'config.json', config)
        write(out / 'metrics.json', metrics)
        from figuras_execucao import render
        render(out, out, config.get('plots', {}), metrics)
        print(out)
        if all('failure' in metrics[method] for method in methods):
            raise SystemExit(1)
    except (ValueError, TypeError, KeyError, OSError, RuntimeError) as exc:
        cli.error(str(exc))


def options(cli, preset):
    cli.add_argument('--config', default=preset, type=Path)
    cli.add_argument('--output-dir')
    cli.add_argument('--device')
    cli.add_argument('--case')


def load_catalog(path):
    entries = read(path)
    for row in entries.values():
        for key in ('path', 'configuration', 'metadata'):
            if key in row:
                row[key] = resolve(row[key], path.parent)
    return entries
