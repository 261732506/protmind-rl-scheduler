"""
Workload Definitions for 4/5/6-card scale simulation.

Three workload types designed to complement thesis conclusions:
  W1-LowLoad:        Light load, tests RL advantage in low-contention
  W2-InteractiveMix:  Interactive + batch mix, tests real-world mixed use
  W3-HeteroAffinity:  Heavy model bias, tests heterogeneous GPU placement
"""

# Model weight distributions (9 models, sums to 1.0)
# Order: ESM2, ProteinMPNN, ESM3, ColabFold, RFdiffusion, ESM-IF1,
#         PeptideDesign, IDR-Generator, AntibodyCDR

WORKLOAD_CONFIGS = {
    'W1-LowLoad': {
        'arrival_rate': 0.3,
        'workflow_fraction': 0.3,
        'deadline_fraction': 0.2,
        'model_weights': [0.15, 0.15, 0.10, 0.08, 0.08, 0.15, 0.10, 0.10, 0.09],
        'description': 'Low arrival rate, uniform model mix, relaxed deadlines',
    },
    'W2-InteractiveMix': {
        'arrival_rate': 0.6,
        'workflow_fraction': 0.5,
        'deadline_fraction': 0.4,
        'model_weights': [0.18, 0.15, 0.12, 0.10, 0.08, 0.12, 0.10, 0.08, 0.07],
        'description': 'Medium load with mixed interactive/batch, moderate deadlines',
    },
    'W3-HeteroAffinity': {
        'arrival_rate': 0.5,
        'workflow_fraction': 0.45,
        'deadline_fraction': 0.35,
        'model_weights': [0.20, 0.05, 0.10, 0.18, 0.10, 0.05, 0.18, 0.07, 0.07],
        'description': 'Heavy-model biased (ColabFold/ESM2/PeptideDesign high), tests GPU affinity',
    },
}

WORKLOAD_NAMES = list(WORKLOAD_CONFIGS.keys())
