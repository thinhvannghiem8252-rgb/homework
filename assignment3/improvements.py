"""Optional, reproducible extension experiments; original grading agents unchanged.

Run from the assignment3 parent: python -m assignment3.improvements
Saves a supplementary Markdown report and figures, but no trajectories/weights.
"""
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
import copy
import math
import random

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from glucose_env import GlucoseEnv, collect_random_episodes
from assignment3.main import STATES, ACTIONS, evaluate
from assignment3.model_based import ModelBasedAgent
from assignment3.q_learning import QLearningAgent

ROOT = Path(__file__).resolve().parent
OFFLINE_BASES = [2026, 7026, 12026, 17026, 22026]
ONLINE_SEEDS = [11, 22, 33, 44, 55]
TRAIN_STEPS = 30000
VALIDATION_BASE = 2_000_000
COLORS = ['#176B87', '#D77828', '#679436', '#A34A74', '#7651a4', '#717981']


def offline_q(data, schedule='fixed', passes=1):
    agent = QLearningAgent(STATES, ACTIONS)
    counts = defaultdict(int)
    for _ in range(passes):
        for episode in data:
            for s, a, reward, ns, done in episode:
                counts[(s, a)] += 1
                n = counts[(s, a)]
                if schedule == 'inverse':
                    agent.alpha = 1.0 / n
                elif schedule == 'sqrt':
                    agent.alpha = 1.0 / math.sqrt(n)
                agent.update(s, a, reward, ns, done)
    return agent


def history_q(data):
    """One-step history, with a distinct START marker for initial state."""
    states = [(current, previous) for current in STATES for previous in ['START'] + STATES]
    agent = QLearningAgent(states, ACTIONS)
    for episode in data:
        previous = 'START'
        for s, a, reward, ns, done in episode:
            agent.update((s, previous), a, reward, (ns, s), done)
            previous = s
    return agent


def evaluate_history(agent):
    totals, hits, lengths, failures = [], 0, 0, 0
    for seed in range(1_000_000, 1_000_500):
        env = GlucoseEnv(seed=seed)
        state, previous, done, total = env.reset(), 'START', False, 0.0
        while not done:
            ns, reward, done, _ = env.step(agent.get_policy((state, previous)))
            previous, state = state, ns
            hits += int(state == 'B3')
            lengths += 1
            total += reward
        totals.append(total)
        failures += int(state == 'B1')
    return {'mean_return': float(np.mean(totals)), 'target_ratio': hits/lengths,
            'b1_rate': failures/500}


def model(data, conservative=False):
    agent = ModelBasedAgent(STATES, ACTIONS)
    agent.learn_model(data)
    if conservative:
        # Demonstration heuristic, not a calibrated confidence bound.
        for key, n in agent.counts.items():
            agent.rewards[key] -= 2.0 / math.sqrt(max(1, n))
    agent.run_value_iteration()
    return agent


def collect_extra(seed, targeted, steps=20000):
    """Collect an equal step budget under two different behavior policies."""
    rng = random.Random(seed + 400_000)
    episode_index = 0
    env = GlucoseEnv(seed=400_000 + seed * 10 + episode_index)
    state, done, trajectory, episodes = env.reset(), False, [], []
    for _ in range(steps):
        # In the targeted group, encourage visits to high bins, with occasional
        # random actions so those bins are not visited under only one action.
        # In B1-B7, P(g) = 0.8 + 0.2 / 4 = 0.85.
        action = ('g' if targeted and state not in ('B8', 'B9') and rng.random() < .8
                  else rng.choice(env.actions))
        ns, reward, done, _ = env.step(action)
        trajectory.append((state, action, reward, ns, done))
        state = ns
        if done:
            episodes.append(trajectory)
            trajectory = []
            episode_index += 1
            env = GlucoseEnv(seed=400_000 + seed * 10 + episode_index)
            state = env.reset()
    if trajectory:
        episodes.append(trajectory)  # The artificial collection cutoff is not done=True.
    return episodes


def validation(agent, n=50):
    returns = []
    for seed in range(VALIDATION_BASE, VALIDATION_BASE+n):
        env = GlucoseEnv(seed=seed)
        s, done, total = env.reset(), False, 0.0
        while not done:
            s, r, done, _ = env.step(agent.get_policy(s))
            total += r
        returns.append(total)
    return mean(returns)


def online(seed, mode):
    """Equal transition budget; action selection RNG separate from environment."""
    decay = .999 if mode == 'slow' else .995
    agent = QLearningAgent(STATES, ACTIONS, epsilon_decay=decay, seed=seed)
    training_return = 0.0
    failures = episodes = episode_steps = 0
    env = GlucoseEnv(seed=3_000_000 + seed*10_000)
    state = env.reset()
    best, best_score, best_step = None, -float('inf'), None
    checkpoints = []
    for t in range(1, TRAIN_STEPS+1):
        if mode == 'restricted' and state in ('B1', 'B2'):
            # Only exploratory choices are restricted. Greedy choice is unchanged.
            if agent.rng.random() < agent.epsilon:
                action = agent.rng.choice(['w', 'g'])
            else:
                action = agent.get_policy(state)
        else:
            action = agent.select_action(state)
        ns, reward, done, _ = env.step(action)
        agent.update(state, action, reward, ns, done)
        training_return += reward
        episode_steps += 1
        state = ns
        if done:
            failures += int(state == 'B1')
            episodes += 1
            if mode != 'fixed':
                agent.decay_epsilon()
            env = GlucoseEnv(seed=3_000_000 + seed*10_000 + episodes)
            state, episode_steps = env.reset(), 0
        if mode == 'decay' and t % 10000 == 0:
            score = validation(agent)
            checkpoints.append((t, score))
            if score > best_score:
                best, best_score, best_step = copy.deepcopy(agent), score, t
    evaluation, _ = evaluate(agent.get_policy)
    result = {'evaluation': evaluation, 'training_return_per_step': training_return/TRAIN_STEPS,
              'episodes_completed': episodes, 'training_b1': failures,
              'final_epsilon': agent.epsilon, 'checkpoints': checkpoints}
    if best is not None:
        selected, _ = evaluate(best.get_policy)
        result['selected_evaluation'] = selected
        result['selected_step'] = best_step
        result['selected_validation_return'] = best_score
    return result


def group_row(results):
    ev = [r['evaluation'] for r in results]
    rets = [r['mean_return'] for r in ev]
    return {'return_mean': mean(rets), 'return_sd': stdev(rets),
            'b3_mean': mean(r['target_ratio'] for r in ev),
            'b1_mean': mean(r['b1_rate'] for r in ev), 'seed_returns': rets}


def plot_results(offline, online_results):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), layout='constrained')
    configurations = [
        ('fixed', 'Q fixed'), ('inverse', 'Q 1/N'), ('sqrt', 'Q 1/sqrt(N)'),
        ('multipass', 'Q 5 passes'), ('history', 'Q + history'),
        ('model', 'Model'), ('conservative', 'Model penalty'), ('extra', 'Model 4k')]
    for idx, (key, _) in enumerate(configurations):
        vals = [r['evaluation']['mean_return'] for r in offline[key]]
        x = np.arange(5)*.045-.09 + idx
        axes[0].scatter(x, vals, color=COLORS[idx % len(COLORS)], s=25, alpha=.8)
        axes[0].plot([idx-.22, idx+.22], [mean(vals)]*2, color='#243444', lw=2)
    axes[0].set_xticks(range(len(configurations)), [name for _,name in configurations], rotation=48, ha='right')
    axes[0].set(title='Offline: 5 independent training sets', ylabel='Final greedy mean return')
    configs = [('fixed', 'Fixed 0.30'), ('decay','Decay 0.995'), ('slow','Decay 0.999'),
               ('restricted','Restricted exploration'), ('selected', 'Validation selection')]
    for idx, (key, _) in enumerate(configs):
        vals = [r['evaluation']['mean_return'] for r in online_results[key]]
        x = np.arange(5)*.045-.09 + idx
        axes[1].scatter(x, vals, color=COLORS[idx], s=25, alpha=.8)
        axes[1].plot([idx-.22, idx+.22], [mean(vals)]*2, color='#243444', lw=2)
    axes[1].set_xticks(range(len(configs)), [name for _,name in configs], rotation=48, ha='right')
    axes[1].set(title='Online: 30,000 training steps per seed', ylabel='Final greedy mean return')
    for ax in axes:
        ax.axhline(0, color='#aaaaaa', lw=.6)
        ax.grid(axis='y', alpha=.15)
    fig.suptitle('Dots: independent training seeds; bar: seed mean; 500 common test episodes')
    fig.savefig(ROOT/'figures'/'07_improvements_comparison.png', dpi=180, bbox_inches='tight')
    plt.close(fig)


def render_report(offline, online_results, models):
    out = ['# 改进算法：补充实验报告', '',
           '> 这些方案均为独立补充实验，评分所需的 `model_based.py`、`q_learning.py` 和原报告中的单遍算法保持原样。', '',
           '## 1. 实验目的与公平比较', '',
           '对比递减学习率、重复更新、加入一阶状态历史、基于访问次数的模型惩罚、增加训练数据，以及不同在线探索策略。离线实验使用五份互不重叠的训练数据，环境种子起点为 2026、7026、12026、17026、22026；每组取 2,000 条，额外数据组取 4,000 条。各组同一训练集由各方法共享。所有最终贪心策略均用同一批 500 个评估环境种子 1000000-1000499 测试。', '',
           '表中平均回报先对每个策略的 500 条回合取均值，再对五个训练种子取均值；标准差是五个训练结果的样本标准差。B3 比例是每个策略动作后 B3 步数之和除以总步数，再对五个训练种子平均；B1 终止率先按回合计算后再平均。样本量只有五个，不把差值解释为确定的总体排序。', '',
           '## 2. 离线改进', '',
           '| 方法 | 经验回合数 | 更新遍数 | 500 回合平均回报：五种子均值 ± 标准差 | B3 时间比例 | B1 终止率 |',
           '|---|---:|---:|---:|---:|---:|']
    labels = [('fixed','Q：固定 α=0.5',2000,1), ('inverse','Q：α=1/N',2000,1),
              ('sqrt','Q：α=1/√N',2000,1), ('multipass','Q：固定 α=0.5',2000,5),
              ('history','Q：增加上一状态',2000,1), ('model','模型法原版',2000,0),
              ('conservative','模型法 + 访问次数惩罚',2000,0), ('extra','模型法：增加数据',4000,0)]
    for key, label, n, passes in labels:
        g = group_row(offline[key])
        out.append(f"| {label} | {n} | {passes if passes else '规划'} | {g['return_mean']:.2f} ± {g['return_sd']:.2f} | {g['b3_mean']*100:.2f}% | {g['b1_mean']*100:.2f}% |")
    out += ['', '固定学习率原版与递减学习率只改变每次更新的步长；`N` 是该状态动作对到本次为止的更新次数。五遍组将同一份数据按原顺序重复五遍，增加的是计算与更新次数，并没有增加独立数据。历史组使用 `(当前状态, 上一状态)` 和初始 `START` 标记，评估时同样只使用动作前可观察的离散状态；它增加了状态数量，未访问组合初始 Q 为零。', '',
            '模型惩罚组在模型估计后，将每个 `(s,a)` 的经验平均奖励减去 `2/√max(1,N(s,a))` 再规划。它只是一个固定强度的保守启发式，不是经过校准的置信下界，也不保证性能或安全；原始课程模型并未改变。4,000 回合组额外使用了双倍轨迹，不能与 2,000 回合组视为相同数据预算。', '',
            '| 离线训练种子 | 固定 α Q | 1/N Q | 1/√N Q | 五遍 Q | 历史 Q | 原模型 | 惩罚模型 | 4,000 回合模型 |',
            '|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    keys = [v[0] for v in labels]
    for i, seed in enumerate(OFFLINE_BASES):
        values = ' | '.join(f"{offline[key][i]['evaluation']['mean_return']:.2f}" for key in keys)
        out.append(f'| {seed} | {values} |')
    out += ['', '### 2.1 定向采样对照', '',
            '在原有 2,000 条随机轨迹之后，两组分别追加 20,000 次交互：一组均匀随机选动作，另一组在 B1-B7 以 80% 概率直接选 `g`，其余 20% 在四个动作中均匀采样，因此 `g` 的总概率为 85%，以促使轨迹更多访问 B8/B9；在 B8/B9 保持均匀随机选择，以覆盖多种动作。该行为策略仅用于教学模拟器的数据收集，并非安全策略。采样在预算结束时可产生不完整轨迹，最后一步不人为标记为终止。两组额外数据的步数相同，但均增加了主实验预算。', '',
            '| 追加数据策略 | 追加样本中 B8/B9 状态动作记录数：五种子平均 | 测试回报：五种子均值 ± 标准差 | B3 时间比例 | B1 终止率 |',
            '|---|---:|---:|---:|---:|']
    for key, label in [('random_extra','均匀随机追加'), ('targeted_extra','高区间定向追加')]:
        runs = offline[key]
        g = group_row(runs)
        coverage = mean(r['extra_high_visits'] for r in runs)
        out.append(f"| {label} | {coverage:.0f} / 20,000 | {g['return_mean']:.2f} ± {g['return_sd']:.2f} | {g['b3_mean']*100:.2f}% | {g['b1_mean']*100:.2f}% |")
    out += ['', '定向采样改变了行为分布，也可能加剧状态聚合偏差；它提高高区间的访问量，并不保证模型误差降低或策略表现改善。B1 是终止后状态，进入后即结束，无法像普通状态一样持续访问；其动作样本仍来自 reset 到 B1 的回合。', '',
            '## 3. 在线探索：固定交互步数', '',
            '每个设置和训练种子均使用 30,000 次环境交互；在回合结束时重置环境并按每回合更新 ε。初始 ε=0.3，下限 0.05，Q-Learning 的 α=0.5。回合结束后以 `3000000 + 10000*训练种子 + 回合编号` 设置环境种子；各方法采用相同种子规则，但动作不同会改变轨迹。最后一个不完整回合包含在训练步数和每步回报中，不计入已结束回合或 B1 终止次数。', '',
            '限制探索组在 B1、B2 **随机探索时**仅从 `w`、`g` 中选择；贪心选择不受限制，所以不是安全保证。验证选择组沿用衰减 0.995 的同一次训练，在第 10,000、20,000、30,000 步用独立的 50 个验证种子选取回报最高的快照，再用原 500 个测试种子评估。验证的额外交互不计入 30,000 次训练预算，跨三个候选选择也会引入验证集选择偏差。', '',
            '| 设置 | 五种子最终回报均值 ± 标准差 | B3 时间比例 | B1 终止率 | 训练每步回报均值 | 平均训练期 B1 次数 |',
            '|---|---:|---:|---:|---:|---:|']
    ol = [('fixed','固定 ε=0.30'), ('decay','每回合衰减 0.995'), ('slow','每回合衰减 0.999'),
          ('restricted','0.995 + 限制低区间探索'), ('selected','0.995 + 验证集选择快照')]
    for key, label in ol:
        runs = online_results[key]
        g = group_row(runs)
        train = mean(r['training_return_per_step'] for r in runs)
        fail = mean(r['training_b1'] for r in runs)
        out.append(f"| {label} | {g['return_mean']:.2f} ± {g['return_sd']:.2f} | {g['b3_mean']*100:.2f}% | {g['b1_mean']*100:.2f}% | {train:.3f} | {fail:.1f} |")
    out += ['', '训练期 B1 次数是每 30,000 步的事件数，不是回合终止率；各组完成回合数不同，因此不能直接用它替代每回合风险。验证选择组与普通 0.995 组训练轨迹相同，差别仅在最终选取的快照。', '',
            '| 在线训练种子 | 固定 | 衰减 0.995 | 衰减 0.999 | 限制探索 | 验证选择 | 验证选中步数 |',
            '|---:|---:|---:|---:|---:|---:|---:|']
    for i, seed in enumerate(ONLINE_SEEDS):
        vals = ' | '.join(f"{online_results[key][i]['evaluation']['mean_return']:.2f}" for key,_ in ol)
        out.append(f"| {seed} | {vals} | {online_results['selected'][i]['selected_step']:,} |")
    out += ['', '![各改进方案的种子间表现](figures/07_improvements_comparison.png)', '',
            '**图 7。** 点代表各训练种子的最终策略在 500 个相同测试种子上的平均回报，横线是五种子平均。横向错开只是为了显示重叠点；相同测试集用于全部方法，因此五个点不代表独立的测试集重复。右图固定了训练交互步数；左图五遍与 4,000 回合方案分别增加更新计算和数据预算。', '',
            '## 4. 结果解读与使用边界', '']
    stats = {key: group_row(runs) for key,runs in offline.items()}
    ostats = {key: group_row(runs) for key,runs in online_results.items()}
    best_off = max(stats, key=lambda k: stats[k]['return_mean'])
    best_online = max(ostats, key=lambda k: ostats[k]['return_mean'])
    out += [f"本次离线实验五种子平均回报最高的标签是 `{best_off}`（{stats[best_off]['return_mean']:.2f}），在线最高的标签是 `{best_online}`（{ostats[best_online]['return_mean']:.2f}）；这是对表中有限实验的描述，可能存在并列，也不是对算法普遍优劣或安全性的证明。回报、B3 比例与 B1 终止率可能相互冲突，选择方案时应同时看三项及跨种子波动。", '',
            '两种递减学习率在此次五组数据中都得到同一测试策略，而固定步长结果波动较大；五遍更新并没有改变这五个最终策略。历史状态组没有稳定提升，可能因为状态空间增加使每个组合的样本更少。限制低区间探索减少了训练期每固定步数内的 B1 次数，但最终策略回报波动更大、B1 终止率也更高；减少训练中的随机危险动作并不必然改善最终贪心策略。模型惩罚和加倍随机轨迹与原模型得到相同评估表现，不能据此断定模型参数完全相同。', '',
            '理论上 1/N 的每对学习率满足平方可和条件，而 1/√N 的平方和发散；两者都还需要充分持续访问和其他收敛条件。此处仅有有限数据，不能由本次结果宣称任一方法已收敛。', '',
            '终止与截断仍遵循课程接口：Q 更新在 `done=True` 时不使用未来项；模型法把进入 B1 的后续价值设为 0，但在 reset 返回 B1 时仍提供首次动作。B3 比例不含 reset 初始状态。所有方法都只使用教学模拟器的可观测离散状态和交互奖励；历史状态和保守模型改变了原任务的设定，因此只是附加研究，不能作为评分所需原算法的替代。', '',
            '下阶段可增加真正独立的训练和测试随机种子、对比更多学习率，报告跨训练集的不确定性；评估此前必须预先确定模型和超参数。模拟结果不构成临床建议。', '',
            '## 5. 复现', '',
            '在 `assignment3` 的上一级目录放置课程原版 `glucose_env.py`，安装 `requirements.txt` 后运行：', '',
            '```bash', 'python -m assignment3.improvements', '```', '',
            '该命令重新运行所有补充实验并生成本报告及图 7，不保存训练轨迹或模型权重。全部实验与图 1-7 可通过 `python -m assignment3.main` 一次复现；仅运行原实验与图 1-6 时使用 `python -m assignment3.main --main-only`。代码与报告由 OpenAI Codex 辅助制作，请遵守课程独立完成和 AI 使用规定。', '']
    (ROOT/'improvements.md').write_text('\n'.join(out), encoding='utf-8')


def main():
    offline = {name: [] for name in ['fixed','inverse','sqrt','multipass','history','model','conservative','extra','random_extra','targeted_extra']}
    for seed in OFFLINE_BASES:
        print(f'Offline training set {seed}...', flush=True)
        data = collect_random_episodes(n_episodes=4000, seed=seed)
        small = data[:2000]
        for name, args in [('fixed', ('fixed',1)), ('inverse', ('inverse',1)),
                           ('sqrt', ('sqrt',1)), ('multipass', ('fixed',5))]:
            agent = offline_q(small, *args)
            ev, _ = evaluate(agent.get_policy)
            offline[name].append({'evaluation': ev})
        offline['history'].append({'evaluation': evaluate_history(history_q(small))})
        for name, corpus, conservative in [('model',small,False), ('conservative',small,True), ('extra',data,False)]:
            agent = model(corpus, conservative)
            ev, _ = evaluate(agent.get_policy)
            offline[name].append({'evaluation': ev})
        for name, targeted in [('random_extra',False), ('targeted_extra',True)]:
            extra = collect_extra(seed, targeted)
            high = sum(s in ('B8', 'B9') for episode in extra for s, _, _, _, _ in episode)
            agent = model(small + extra)
            ev, _ = evaluate(agent.get_policy)
            offline[name].append({'evaluation': ev, 'extra_high_visits': high})
    online_results = {name: [] for name in ['fixed','decay','slow','restricted','selected']}
    for mode in ('fixed','decay','slow','restricted'):
        for seed in ONLINE_SEEDS:
            print(f'Online {mode}, seed {seed}...', flush=True)
            r = online(seed, mode)
            online_results[mode].append(r)
            if mode == 'decay':
                selected = dict(r)
                selected['evaluation'] = r['selected_evaluation']
                online_results['selected'].append(selected)
    plot_results(offline, online_results)
    render_report(offline, online_results, None)
    print('Supplementary report and figure complete.', flush=True)


if __name__ == '__main__':
    main()
