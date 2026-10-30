"""Reproduce all seven report figures with: python -m assignment3.main.

Use --main-only to run only the original experiments (figures 1-6).

Place the unmodified course glucose_env.py next to assignment3/. No trajectories
or model weights are saved. The optional summary is a local diagnostic only.
"""
import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from glucose_env import GlucoseEnv, collect_random_episodes
from assignment3.model_based import ModelBasedAgent
from assignment3.q_learning import QLearningAgent

STATES = [f'B{i}' for i in range(1, 10)]
ACTIONS = ['w', 'g', 'i1', 'i2']
TRAIN_SEED, EVAL_BASE = 2026, 1_000_000
ONLINE_SEEDS = [11, 22, 33, 44, 55]
ROOT = Path(__file__).resolve().parent
COLORS = ['#176B87', '#D77828', '#679436', '#A34A74']


def collect_data():
    # Course-provided public collector, with the published default seed.
    return collect_random_episodes(n_episodes=2000, seed=TRAIN_SEED)


def evaluate(policy, n=500):
    rows = []
    for ep in range(n):
        env = GlucoseEnv(seed=EVAL_BASE + ep)
        state = env.reset()
        initial_b1 = state == 'B1'
        total, hits, steps, done = 0.0, 0, 0, False
        while not done:
            state, reward, done, _ = env.step(policy(state))
            total += reward
            hits += int(state == 'B3')
            steps += 1
        rows.append([total, hits, steps, int(state == 'B1'), int(initial_b1)])
    rows = np.array(rows, dtype=float)
    mean = float(rows[:, 0].mean())
    half = float(1.96 * rows[:, 0].std(ddof=1) / np.sqrt(n))
    k, z = int(rows[:, 3].sum()), 1.96
    p = k / n
    midpoint = (p + z*z/(2*n)) / (1+z*z/n)
    radius = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1+z*z/n)
    indices = np.random.default_rng(825).integers(0, n, (2000, n))
    ratios = rows[indices, 1].sum(axis=1) / rows[indices, 2].sum(axis=1)
    return {
        'mean_return': mean, 'return_sd': float(rows[:, 0].std(ddof=1)),
        'return_ci': [mean-half, mean+half],
        'target_ratio': float(rows[:, 1].sum()/rows[:, 2].sum()),
        'target_ci': np.quantile(ratios, [0.025, 0.975]).tolist(),
        'b1_rate': p, 'b1_ci': [float(midpoint-radius), float(midpoint+radius)],
        'b1_count': k, 'mean_length': float(rows[:, 2].mean()),
        'steps': int(rows[:, 2].sum()), 'target_steps': int(rows[:, 1].sum()),
        'initial_b1_count': int(rows[:, 4].sum()), 'n': n,
    }, rows


def online_train(seed, mode):
    agent = QLearningAgent(STATES, ACTIONS, seed=seed)
    returns, lengths, failures, epsilons, visits = [], [], [], [], set()
    for ep in range(2000):
        env = GlucoseEnv(seed=500_000 + seed*10_000 + ep)
        state, done, total, length = env.reset(), False, 0.0, 0
        epsilons.append(agent.epsilon)
        while not done:
            action = agent.select_action(state)
            visits.add((state, action))
            ns, reward, done, _ = env.step(action)
            agent.update(state, action, reward, ns, done)
            total += reward
            length += 1
            state = ns
        returns.append(total)
        lengths.append(length)
        failures.append(int(state == 'B1'))
        if mode == 'decay':
            agent.decay_epsilon()
    evaluation, _ = evaluate(agent.get_policy)
    return {'seed': seed, 'returns': returns, 'lengths': lengths,
            'failures': failures, 'epsilons': epsilons,
            'visited_pairs': len(visits), 'evaluation': evaluation}


def save_figure(fig, name):
    fig.savefig(ROOT / 'figures' / name, dpi=180, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def make_figures(mb, ablations, ql, online):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.titleweight': 'bold', 'axes.labelcolor': '#283845'})
    (ROOT / 'figures').mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(11, 4.7), layout='constrained')
    x = np.arange(9)
    for i, a in enumerate(ACTIONS):
        ys = [mb.counts[(s, a)] for s in STATES]
        bars = ax.bar(x+(i-1.5)*.20, ys, width=.19, label=a, color=COLORS[i])
        ax.bar_label(bars, fontsize=6.5, rotation=90, padding=3)
    ax.set_yscale('symlog', linthresh=1)
    ax.set_ylim(0, max(mb.counts.values())*4)
    ax.set_xticks(x, STATES)
    ax.set_ylabel('Observed transitions (symlog scale)')
    ax.set_title('Uniform-random dataset: visits to all 36 state-action pairs')
    ax.legend(ncol=4, loc='upper right')
    save_figure(fig, '01_visit_counts.png')

    fig, ax = plt.subplots(figsize=(9, 3.5), layout='constrained')
    ax.semilogy(range(1, len(mb.deltas)+1), mb.deltas, color=COLORS[0], lw=2)
    ax.axhline(1e-4, ls='--', color=COLORS[1], label='Stopping threshold = 0.0001')
    ax.set(xlabel='Synchronous sweep', ylabel='Maximum absolute value change',
           title='Value iteration on the learned model')
    ax.legend()
    save_figure(fig, '02_value_iteration.png')

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.7), layout='constrained')
    labels = ['500', '1,000', '2,000']
    for ax, metric, ci, title, scale in zip(axes,
            ['mean_return', 'target_ratio', 'b1_rate'],
            ['return_ci', 'target_ci', 'b1_ci'],
            ['Mean undiscounted return', 'Time in B3 (%)', 'B1 termination (%)'], [1, 100, 100]):
        ys = np.array([a['evaluation'][metric]*scale for a in ablations])
        lo = np.array([a['evaluation'][ci][0]*scale for a in ablations])
        hi = np.array([a['evaluation'][ci][1]*scale for a in ablations])
        ax.errorbar(range(3), ys, yerr=[ys-lo, hi-ys], color=COLORS[0], marker='o', capsize=4)
        ax.set_xticks(range(3), labels)
        ax.set(xlabel='Training episodes', title=title)
        ax.grid(axis='y', alpha=.15)
    fig.suptitle('Model-based data ablation | same 500 evaluation seeds | 95% intervals')
    save_figure(fig, '03_data_ablation.png')

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
    for ax, table, title in zip(axes,
            [[[mb.get_action_value(s,a) for a in ACTIONS] for s in STATES],
             [[ql.get_q_value(s,a) for a in ACTIONS] for s in STATES]],
            ['Model-based action values', 'One-pass Q-learning values']):
        arr = np.asarray(table)
        ax.imshow(arr, cmap='YlGnBu', aspect='auto')
        ax.set_xticks(range(4), ACTIONS)
        ax.set_yticks(range(9), STATES)
        ax.set_title(title)
        cutoff = (arr.min()+arr.max())/2
        for i in range(9):
            for j in range(4):
                ax.text(j, i, f'{arr[i,j]:.2f}', ha='center', va='center',
                        color='white' if arr[i,j] > cutoff else '#152839', fontsize=8)
    save_figure(fig, '04_action_values.png')

    fig, axes = plt.subplots(2, 1, figsize=(10, 6.6), layout='constrained', sharex=True)
    xx = np.arange(50, 2001)
    for mode, color, label in [('fixed', COLORS[1], 'Fixed epsilon = 0.30'),
                                ('decay', COLORS[0], 'Decaying epsilon (floor 0.05)')]:
        smooth = np.array([np.convolve(run['returns'], np.ones(50)/50, mode='valid')
                           for run in online[mode]])
        for curve in smooth:
            axes[0].plot(xx, curve, color=color, alpha=.13, lw=.7)
        mean, sd = smooth.mean(axis=0), smooth.std(axis=0, ddof=1)
        axes[0].plot(xx, mean, color=color, lw=1.7, label=label)
        axes[0].fill_between(xx, mean-sd, mean+sd, color=color, alpha=.14)
        failure = np.array([np.convolve(run['failures'], np.ones(50)/50, mode='valid')
                            for run in online[mode]])
        axes[1].plot(xx, 100*failure.mean(axis=0), color=color, lw=1.5, label=label)
    axes[0].set(title='Online training: five seeds, trailing window = 50',
                ylabel='Undiscounted training return')
    axes[0].legend(loc='upper left', fontsize=8)
    axes[1].set(xlabel='Training episode', ylabel='B1 termination (%)')
    for ax in axes:
        ax.grid(axis='y', alpha=.15)
    save_figure(fig, '05_online_learning.png')

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), layout='constrained')
    for mode, color in [('fixed', COLORS[1]), ('decay', COLORS[0])]:
        axes[0].plot(range(1, 2001), online[mode][0]['epsilons'], color=color, label=mode)
    axes[0].set(title='Exploration schedule', xlabel='Episode', ylabel='Epsilon used')
    axes[0].legend()
    for i, mode in enumerate(('fixed', 'decay')):
        vals = [r['evaluation']['mean_return'] for r in online[mode]]
        axes[1].scatter([i]*5, vals, color=COLORS[1-i], s=35, zorder=3)
        axes[1].plot([i-.18, i+.18], [np.mean(vals)]*2, color='#263745', lw=2)
    axes[1].set_xticks([0,1], ['Fixed', 'Decay'])
    axes[1].set(title='Final greedy evaluation (500 episodes/seed)', ylabel='Mean return')
    save_figure(fig, '06_exploration_and_evaluation.png')


def run():
    print('Collecting 2,000 shared random-policy episodes...', flush=True)
    data = collect_data()
    ablations = []
    for n in (500, 1000, 2000):
        mb = ModelBasedAgent(STATES, ACTIONS)
        mb.learn_model(data[:n])
        mb.run_value_iteration()
        evaluation, mb_rows = evaluate(mb.get_policy)
        ablations.append({'episodes': n, 'transitions': sum(map(len, data[:n])),
                          'policy': {s: mb.get_policy(s) for s in STATES},
                          'evaluation': evaluation, 'iterations': mb.iterations,
                          'last_delta': mb.deltas[-1],
                          'unseen_pairs': sum(v == 0 for v in mb.counts.values())})
        print(f"Model-based {n}: mean return {evaluation['mean_return']:.3f}", flush=True)
    ql = QLearningAgent(STATES, ACTIONS, seed=42)
    ql.learn(data)
    q_eval, q_rows = evaluate(ql.get_policy)
    diff = mb_rows[:,0] - q_rows[:,0]
    half = 1.96 * diff.std(ddof=1)/np.sqrt(500)
    comparison = {'agreement': sum(mb.get_policy(s) == ql.get_policy(s) for s in STATES[1:])/8,
                  'return_difference': float(diff.mean()),
                  'paired_ci': [float(diff.mean()-half), float(diff.mean()+half)]}
    # A separately labelled sensitivity example for analysis.md; it does not
    # replace or alter the shared default-seed experiment above.
    alternate = collect_random_episodes(n_episodes=2000, seed=2027)
    alt_mb = ModelBasedAgent(STATES, ACTIONS)
    alt_mb.learn_model(alternate)
    alt_mb.run_value_iteration()
    alt_q = QLearningAgent(STATES, ACTIONS)
    alt_q.learn(alternate)
    alt_mb_eval, _ = evaluate(alt_mb.get_policy)
    alt_q_eval, _ = evaluate(alt_q.get_policy)
    sensitivity = {'seed': 2027, 'transitions': sum(map(len, alternate)),
                   'model_policy': {s: alt_mb.get_policy(s) for s in STATES},
                   'q_policy': {s: alt_q.get_policy(s) for s in STATES},
                   'model_action_values': {s: [alt_mb.get_action_value(s,a) for a in ACTIONS] for s in STATES},
                   'q_values': {s: [alt_q.get_q_value(s,a) for a in ACTIONS] for s in STATES},
                   'model_evaluation': alt_mb_eval, 'q_evaluation': alt_q_eval}
    online = {'fixed': [], 'decay': []}
    for mode in online:
        for seed in ONLINE_SEEDS:
            result = online_train(seed, mode)
            online[mode].append(result)
            print(f"Online {mode}, seed {seed}: final greedy return "
                  f"{result['evaluation']['mean_return']:.3f}", flush=True)
    make_figures(mb, ablations, ql, online)
    return {
        'metadata': {'python': sys.version.split()[0], 'numpy': np.__version__,
                     'matplotlib': matplotlib.__version__, 'train_environment_seed': TRAIN_SEED,
                     'evaluation_seed_base': EVAL_BASE,
                     'online_seeds': ONLINE_SEEDS},
        'dataset': {'episodes': len(data), 'transitions': sum(map(len,data)),
                    'b1_endings': sum(ep[-1][3] == 'B1' for ep in data),
                    'truncations': sum(ep[-1][3] != 'B1' for ep in data),
                    'initial_b1': sum(ep[0][0] == 'B1' for ep in data),
                    'counts': {s: [mb.counts[(s,a)] for a in ACTIONS] for s in STATES}},
        'model_based': {'values': {s: mb.get_value(s) for s in STATES},
                        'action_values': {s: [mb.get_action_value(s,a) for a in ACTIONS] for s in STATES},
                        'rewards': {s: [mb.get_reward(s,a) for a in ACTIONS] for s in STATES},
                        'b4_transition': {a: mb.get_transition('B4',a) for a in ACTIONS}},
        'ablations': ablations,
        'q_learning': {'q': {s: [ql.get_q_value(s,a) for a in ACTIONS] for s in STATES},
                       'policy': {s: ql.get_policy(s) for s in STATES}, 'evaluation': q_eval},
        'comparison': comparison, 'sensitivity': sensitivity,
        'online': {mode: [{'seed': r['seed'], 'evaluation': r['evaluation'],
                          'last50_return': float(np.mean(r['returns'][-50:])),
                          'last50_b1': float(np.mean(r['failures'][-50:])),
                          'training_steps': sum(r['lengths']),
                          'training_return': float(sum(r['returns'])),
                          'training_b1': sum(r['failures']),
                          'visited_pairs': len(r['visited_pairs']) if isinstance(r['visited_pairs'], set) else r['visited_pairs']}
                         for r in runs] for mode, runs in online.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, help='Optional original-experiment diagnostic JSON; do not submit')
    parser.add_argument('--main-only', action='store_true',
                        help='Run only original experiments and regenerate figures 1-6')
    args = parser.parse_args()
    summary = run()
    if args.summary:
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        args.summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    if args.main_only:
        print('Done: original experiments complete; figures 1-6 regenerated.', flush=True)
    else:
        from assignment3.improvements import main as run_improvements
        print('Running supplementary experiments for figure 7...', flush=True)
        run_improvements()
        print('Done: all seven report figures regenerated.', flush=True)


if __name__ == '__main__':
    main()
