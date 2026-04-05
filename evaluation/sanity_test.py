#!/usr/bin/env python3
"""
Sanity Test: 反事实测试验证RL决策是否真正生效

这个脚本执行三个关键测试：
1. 强制最烂策略测试 - 如果指标不变，说明动作没生效
2. 决策对比测试 - 打印SAPC vs LRU的驱逐决策
3. WAPO执行路径验证 - 确认GNN输出是否被使用
"""

import sys
import os
import time
import random
import numpy as np
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from proteinmind.algorithms.sapc import (
    ImprovedSimilarityAwareCache, LRUCache, CacheEntry
)


def test_worst_policy_sapc():
    """
    测试1: 强制最烂策略 - MRU (Most Recently Used) 驱逐

    如果MRU的命中率与LRU相同或接近，说明：
    - 要么测试数据没有时间局部性
    - 要么驱逐决策根本没生效
    """
    print("=" * 60)
    print("TEST 1: 强制最烂策略测试 (MRU vs LRU)")
    print("=" * 60)

    # 生成有强时间局部性的访问序列
    np.random.seed(42)
    num_unique = 100
    num_accesses = 2000

    # Zipf分布 + 时间局部性
    sequences = [f"SEQ_{i}_" + "A" * (50 + i % 50) for i in range(num_unique)]

    # 生成访问模式：最近访问的更可能再次访问
    access_pattern = []
    recent_window = []
    window_size = 20

    for _ in range(num_accesses):
        if recent_window and random.random() < 0.7:  # 70%概率访问最近的
            idx = random.choice(recent_window[-window_size:])
        else:
            # Zipf分布选择
            idx = int(np.random.zipf(1.5) - 1) % num_unique

        access_pattern.append(idx)
        recent_window.append(idx)

    cache_size = 20 * 1024 * 1024  # 20MB - 只能存约20个序列

    # 1. LRU Cache
    lru = LRUCache(max_size_bytes=cache_size)
    lru_hits = 0
    lru_decisions = []

    for i, idx in enumerate(access_pattern):
        seq = sequences[idx]
        embedding = np.random.randn(320).astype(np.float32)

        cached, hit_type = lru.get(seq)
        if hit_type != 'miss':
            lru_hits += 1
        else:
            # 记录驱逐前的状态
            if len(lru.cache) >= 15:  # 接近满
                entries = list(lru.cache.values())
                lru_rank = sorted(range(len(entries)),
                                 key=lambda x: entries[x].last_access)
                if i < 50:  # 记录前50次
                    lru_decisions.append({
                        'access_idx': i,
                        'seq_idx': idx,
                        'would_evict_rank': 0,  # LRU总是驱逐rank 0
                        'cache_size': len(entries)
                    })
            lru.put(seq, embedding)

    lru_hit_rate = lru_hits / len(access_pattern)

    # 2. MRU Cache (最烂策略 - 驱逐最近使用的)
    class MRUCache:
        """Most Recently Used - 故意最烂的策略"""
        def __init__(self, max_size_bytes):
            self.max_size_bytes = max_size_bytes
            self.current_size = 0
            self.cache = {}

        def get(self, sequence):
            import hashlib
            seq_hash = hashlib.sha256(sequence.encode()).hexdigest()[:16]
            if seq_hash in self.cache:
                self.cache[seq_hash]['last_access'] = time.time()
                self.cache[seq_hash]['access_count'] += 1
                return self.cache[seq_hash]['embedding'], 'exact'
            return None, 'miss'

        def put(self, sequence, embedding):
            import hashlib
            seq_hash = hashlib.sha256(sequence.encode()).hexdigest()[:16]

            entry_size = embedding.nbytes + len(sequence)

            # MRU驱逐：驱逐最近访问的！
            while self.current_size + entry_size > self.max_size_bytes and self.cache:
                # 找最近访问的（MRU）
                mru_key = max(self.cache.keys(),
                             key=lambda k: self.cache[k]['last_access'])
                self.current_size -= self.cache[mru_key]['size']
                del self.cache[mru_key]

            self.cache[seq_hash] = {
                'embedding': embedding,
                'sequence': sequence,
                'last_access': time.time(),
                'access_count': 1,
                'size': entry_size
            }
            self.current_size += entry_size

    mru = MRUCache(max_size_bytes=cache_size)
    mru_hits = 0

    for idx in access_pattern:
        seq = sequences[idx]
        embedding = np.random.randn(320).astype(np.float32)

        cached, hit_type = mru.get(seq)
        if hit_type != 'miss':
            mru_hits += 1
        else:
            mru.put(seq, embedding)

    mru_hit_rate = mru_hits / len(access_pattern)

    # 3. Random驱逐
    class RandomCache:
        """随机驱逐"""
        def __init__(self, max_size_bytes):
            self.max_size_bytes = max_size_bytes
            self.current_size = 0
            self.cache = {}

        def get(self, sequence):
            import hashlib
            seq_hash = hashlib.sha256(sequence.encode()).hexdigest()[:16]
            if seq_hash in self.cache:
                return self.cache[seq_hash]['embedding'], 'exact'
            return None, 'miss'

        def put(self, sequence, embedding):
            import hashlib
            seq_hash = hashlib.sha256(sequence.encode()).hexdigest()[:16]

            entry_size = embedding.nbytes + len(sequence)

            while self.current_size + entry_size > self.max_size_bytes and self.cache:
                # 随机驱逐
                random_key = random.choice(list(self.cache.keys()))
                self.current_size -= self.cache[random_key]['size']
                del self.cache[random_key]

            self.cache[seq_hash] = {
                'embedding': embedding,
                'sequence': sequence,
                'size': entry_size
            }
            self.current_size += entry_size

    random.seed(42)
    rand_cache = RandomCache(max_size_bytes=cache_size)
    rand_hits = 0

    for idx in access_pattern:
        seq = sequences[idx]
        embedding = np.random.randn(320).astype(np.float32)

        cached, hit_type = rand_cache.get(seq)
        if hit_type != 'miss':
            rand_hits += 1
        else:
            rand_cache.put(seq, embedding)

    rand_hit_rate = rand_hits / len(access_pattern)

    print(f"\n访问模式: {num_accesses}次访问, {num_unique}个唯一序列")
    print(f"缓存容量: 约{cache_size // (1024*1024)}MB (约20个序列)")
    print(f"\n结果:")
    print(f"  LRU命中率:    {lru_hit_rate:.4f}")
    print(f"  MRU命中率:    {mru_hit_rate:.4f} (故意最烂)")
    print(f"  Random命中率: {rand_hit_rate:.4f}")

    diff_lru_mru = abs(lru_hit_rate - mru_hit_rate)

    print(f"\n诊断:")
    if diff_lru_mru < 0.01:
        print("  ⚠️  警告: LRU和MRU命中率几乎相同!")
        print("     这说明驱逐策略对结果影响很小，可能原因:")
        print("     1. 访问模式没有足够的时间局部性")
        print("     2. 缓存太大或太小")
        print("     3. 测试数据不够区分不同策略")
    else:
        print(f"  ✓ LRU比MRU好 {(lru_hit_rate - mru_hit_rate)*100:.1f}%")
        print("     驱逐策略确实影响结果，问题可能在SAPC实现")

    return {
        'lru': lru_hit_rate,
        'mru': mru_hit_rate,
        'random': rand_hit_rate,
        'diff': diff_lru_mru
    }


def test_sapc_decision_trace():
    """
    测试2: 打印SAPC的实际驱逐决策，与LRU对比

    如果SAPC的驱逐序列与LRU完全相同，说明RL没有真正改变决策
    """
    print("\n" + "=" * 60)
    print("TEST 2: SAPC vs LRU 决策对比")
    print("=" * 60)

    np.random.seed(42)
    random.seed(42)

    # 简单测试序列
    sequences = [f"SEQ_{i}_" + "A" * (100 + i * 10) for i in range(30)]
    embeddings = {f"SEQ_{i}": np.random.randn(320).astype(np.float32)
                  for i in range(30)}

    # 访问模式：先填满缓存，然后访问新序列触发驱逐
    access_pattern = list(range(20)) + [25, 0, 26, 1, 27, 2, 28, 3, 29, 4] * 5

    cache_size = 15 * 1024 * 1024  # 约15个序列

    # SAPC
    sapc = ImprovedSimilarityAwareCache(
        max_size_bytes=cache_size,
        similarity_threshold=0.5,
        use_rl=True,
        pretrain=False  # 不预训练，看原始RL行为
    )

    sapc_evictions = []
    sapc_hits = 0

    print("\nSAPC决策追踪:")
    for i, idx in enumerate(access_pattern):
        seq = sequences[idx]
        seq_id = f"SEQ_{idx}"
        embedding = embeddings[seq_id]

        # 记录驱逐前状态
        before_keys = set(sapc.cache.keys())

        cached, hit_type = sapc.get(seq)
        if hit_type != 'miss':
            sapc_hits += 1
        else:
            sapc.put(seq, embedding)

        # 检查是否发生驱逐
        after_keys = set(sapc.cache.keys())
        evicted = before_keys - after_keys

        if evicted and i < 50:
            # 找出被驱逐的是哪个序列
            for evicted_hash in evicted:
                sapc_evictions.append({
                    'step': i,
                    'accessed': idx,
                    'evicted_hash': evicted_hash[:8],
                    'cache_size': len(after_keys)
                })
                print(f"  Step {i}: 访问SEQ_{idx}, 驱逐{evicted_hash[:8]}")

    # LRU
    lru = LRUCache(max_size_bytes=cache_size)
    lru_evictions = []
    lru_hits = 0

    print("\nLRU决策追踪:")
    for i, idx in enumerate(access_pattern):
        seq = sequences[idx]
        seq_id = f"SEQ_{idx}"
        embedding = embeddings[seq_id]

        before_keys = set(lru.cache.keys())

        cached, hit_type = lru.get(seq)
        if hit_type != 'miss':
            lru_hits += 1
        else:
            lru.put(seq, embedding)

        after_keys = set(lru.cache.keys())
        evicted = before_keys - after_keys

        if evicted and i < 50:
            for evicted_hash in evicted:
                lru_evictions.append({
                    'step': i,
                    'accessed': idx,
                    'evicted_hash': evicted_hash[:8],
                    'cache_size': len(after_keys)
                })
                print(f"  Step {i}: 访问SEQ_{idx}, 驱逐{evicted_hash[:8]}")

    print(f"\n结果:")
    print(f"  SAPC命中: {sapc_hits}/{len(access_pattern)} = {sapc_hits/len(access_pattern):.4f}")
    print(f"  LRU命中:  {lru_hits}/{len(access_pattern)} = {lru_hits/len(access_pattern):.4f}")
    print(f"  SAPC驱逐次数: {len(sapc_evictions)}")
    print(f"  LRU驱逐次数:  {len(lru_evictions)}")

    # 比较驱逐序列
    if sapc_evictions and lru_evictions:
        sapc_seq = [e['evicted_hash'] for e in sapc_evictions[:20]]
        lru_seq = [e['evicted_hash'] for e in lru_evictions[:20]]

        same_count = sum(1 for s, l in zip(sapc_seq, lru_seq) if s == l)
        print(f"\n驱逐决策对比 (前{min(20, len(sapc_seq))}次):")
        print(f"  相同决策: {same_count}/{min(len(sapc_seq), len(lru_seq))}")

        if same_count == min(len(sapc_seq), len(lru_seq)):
            print("  ⚠️  警告: SAPC的驱逐决策与LRU完全相同!")
            print("     RL可能没有真正改变决策，检查:")
            print("     1. epsilon是否太高(总是随机)")
            print("     2. Q网络输出是否正确")
            print("     3. select_eviction_candidate是否被调用")
        else:
            print(f"  ✓ SAPC做出了{min(len(sapc_seq), len(lru_seq)) - same_count}个不同决策")

    return {
        'sapc_hits': sapc_hits,
        'lru_hits': lru_hits,
        'sapc_evictions': len(sapc_evictions),
        'lru_evictions': len(lru_evictions)
    }


def test_sapc_rl_path():
    """
    测试3: 验证SAPC的RL路径是否真正执行
    """
    print("\n" + "=" * 60)
    print("TEST 3: SAPC RL执行路径验证")
    print("=" * 60)

    np.random.seed(42)

    cache_size = 10 * 1024 * 1024

    sapc = ImprovedSimilarityAwareCache(
        max_size_bytes=cache_size,
        similarity_threshold=0.5,
        use_rl=True,
        pretrain=False
    )

    print(f"\nSAPC配置检查:")
    print(f"  use_rl: {sapc.use_rl}")
    print(f"  rl_policy存在: {sapc.rl_policy is not None}")

    if sapc.rl_policy:
        print(f"  epsilon: {sapc.rl_policy.epsilon}")
        print(f"  replay_buffer大小: {len(sapc.rl_policy.replay_buffer)}")
        print(f"  training_steps: {sapc.rl_policy.training_steps}")

    # 填充缓存
    sequences = [f"TEST_SEQ_{i}_" + "A" * 200 for i in range(20)]

    for i, seq in enumerate(sequences[:15]):
        embedding = np.random.randn(320).astype(np.float32)
        sapc.put(seq, embedding)

    print(f"\n填充后:")
    print(f"  缓存条目数: {len(sapc.cache)}")
    print(f"  缓存大小: {sapc.current_size_bytes / (1024*1024):.2f}MB")

    if sapc.rl_policy:
        print(f"  replay_buffer大小: {len(sapc.rl_policy.replay_buffer)}")

    # 触发驱逐
    print(f"\n触发驱逐测试:")
    for i in range(15, 20):
        seq = sequences[i]
        embedding = np.random.randn(320).astype(np.float32)

        before_size = len(sapc.cache)
        sapc.put(seq, embedding)
        after_size = len(sapc.cache)

        print(f"  插入SEQ_{i}: 缓存 {before_size} -> {after_size}")

    if sapc.rl_policy:
        print(f"\n驱逐后RL状态:")
        print(f"  replay_buffer大小: {len(sapc.rl_policy.replay_buffer)}")
        print(f"  training_steps: {sapc.rl_policy.training_steps}")
        print(f"  epsilon: {sapc.rl_policy.epsilon}")

    # 检查Q网络输出
    if sapc.rl_policy and sapc.cache:
        print(f"\nQ网络输出检查:")
        entries = list(sapc.cache.values())[:3]
        cache_stats = sapc._get_cache_stats()

        import torch
        for i, entry in enumerate(entries):
            state = sapc.rl_policy.get_state_features(entry, cache_stats)
            print(f"\n  Entry {i} state (16维):")
            print(f"    {state[:8]}")
            print(f"    {state[8:]}")

            with torch.no_grad():
                q_values = sapc.rl_policy.policy_net(torch.FloatTensor(state))
                print(f"    Q-values: keep={q_values[0].item():.4f}, evict={q_values[1].item():.4f}")


def test_benchmark_trace_comparison():
    """
    测试4: 在相同trace下比较SAPC和LRU
    """
    print("\n" + "=" * 60)
    print("TEST 4: 固定Trace对比测试")
    print("=" * 60)

    # 固定随机种子
    np.random.seed(12345)
    random.seed(12345)

    # 生成固定的访问trace
    num_unique = 50
    sequences = [f"TRACE_SEQ_{i}_" + "ACGT" * (25 + i * 2) for i in range(num_unique)]
    embeddings = {i: np.random.randn(320).astype(np.float32) for i in range(num_unique)}

    # Zipf分布访问
    trace = []
    for _ in range(1000):
        idx = int(np.random.zipf(1.3) - 1) % num_unique
        trace.append(idx)

    cache_size = 10 * 1024 * 1024  # 约10个序列

    # 运行多次取平均
    results = {'sapc': [], 'lru': []}

    for run in range(3):
        # SAPC
        np.random.seed(42 + run)
        random.seed(42 + run)

        sapc = ImprovedSimilarityAwareCache(
            max_size_bytes=cache_size,
            similarity_threshold=0.5,
            use_rl=True,
            pretrain=True
        )

        sapc_hits = 0
        for idx in trace:
            cached, hit_type = sapc.get(sequences[idx])
            if hit_type != 'miss':
                sapc_hits += 1
            else:
                sapc.put(sequences[idx], embeddings[idx])

            # 定期训练
            if len(sapc.cache) > 5:
                sapc.train_rl_policy(num_steps=5)

        results['sapc'].append(sapc_hits / len(trace))

        # LRU
        lru = LRUCache(max_size_bytes=cache_size)
        lru_hits = 0
        for idx in trace:
            cached, hit_type = lru.get(sequences[idx])
            if hit_type != 'miss':
                lru_hits += 1
            else:
                lru.put(sequences[idx], embeddings[idx])

        results['lru'].append(lru_hits / len(trace))

    print(f"\n3次运行结果:")
    print(f"  SAPC: {results['sapc']}")
    print(f"  LRU:  {results['lru']}")
    print(f"\n平均:")
    print(f"  SAPC: {np.mean(results['sapc']):.4f} ± {np.std(results['sapc']):.4f}")
    print(f"  LRU:  {np.mean(results['lru']):.4f} ± {np.std(results['lru']):.4f}")

    diff = np.mean(results['sapc']) - np.mean(results['lru'])
    print(f"\n差异: {diff*100:.2f}%")

    if abs(diff) < 0.001:
        print("  ⚠️  SAPC和LRU结果几乎完全相同!")

    return results


if __name__ == "__main__":
    print("ProteinMind RL算法 Sanity Test")
    print("=" * 60)

    # 测试1: 最烂策略
    result1 = test_worst_policy_sapc()

    # 测试2: 决策对比
    result2 = test_sapc_decision_trace()

    # 测试3: RL路径验证
    test_sapc_rl_path()

    # 测试4: 固定trace对比
    result4 = test_benchmark_trace_comparison()

    print("\n" + "=" * 60)
    print("总结")
    print("=" * 60)

    issues = []

    if result1['diff'] < 0.05:
        issues.append("驱逐策略对结果影响很小 - 需要更好的测试数据")

    if abs(result1['lru'] - result1['mru']) < 0.01:
        issues.append("LRU和MRU几乎相同 - 访问模式可能没有时间局部性")

    if result2['sapc_hits'] == result2['lru_hits']:
        issues.append("SAPC和LRU命中数完全相同 - RL可能没生效")

    if issues:
        print("\n发现的问题:")
        for i, issue in enumerate(issues, 1):
            print(f"  {i}. {issue}")
    else:
        print("\n✓ 基本检查通过，问题可能在其他地方")
