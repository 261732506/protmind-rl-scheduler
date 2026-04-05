#!/usr/bin/env python3
"""
Double-Verification Experiments for Thesis 7.6.9
=================================================
Runs each experiment TWICE, compares results, and cross-checks
against known ground truth from UniProt/ExPASy.

ALL data must be real and auditable. No fabrication.
"""

import requests
import json
import time
import os
from datetime import datetime

BASE_URL = "http://localhost:8000"
RESULTS_DIR = "/home/linux/protein/evaluation/cross_platform_results"
os.makedirs(RESULTS_DIR, exist_ok=True)

# ============================================================
# KNOWN GROUND TRUTH (from UniProt / ExPASy ProtParam / PDB)
# ============================================================
GROUND_TRUTH = {
    "human_lysozyme_P61626": {
        "source": "UniProt P61626 + ExPASy ProtParam",
        "length": 130,
        "molecular_weight": 14701.0,  # ExPASy ProtParam: 14701.16 Da
        "isoelectric_point": 9.38,    # ExPASy ProtParam
        "instability_index": 31.73,   # ExPASy ProtParam (stable: <40)
        "gravy": -0.462,              # ExPASy ProtParam
        "known_function": "Lysozyme C (EC 3.2.1.17), hydrolysis of peptidoglycan",
        "known_structure": "alpha+beta fold, PDB 1LZ1/1REX",
    },
    "ubiquitin_P0CG48": {
        "source": "UniProt P0CG48 + ExPASy ProtParam",
        "length": 76,
        "molecular_weight": 8564.84,  # ExPASy ProtParam
        "isoelectric_point": 6.56,    # ExPASy ProtParam
        "instability_index": 14.89,   # ExPASy ProtParam (very stable)
        "gravy": -0.489,              # ExPASy ProtParam
        "known_function": "Ubiquitin, protein degradation tag",
        "known_structure": "beta-grasp fold, PDB 1UBQ",
    },
    "gfp_P42212": {
        "source": "UniProt P42212 (avGFP)",
        "length": 238,
        "molecular_weight": 26870.0,  # approximate for mature GFP
        "known_function": "Green fluorescent protein, bioluminescence",
        "known_structure": "beta-barrel (11 strands), PDB 1EMA/1GFL",
        "alphafold_db_plddt": 96.7,  # from our previous H2H test
        "esmfold_plddt": 44.0,       # from our previous H2H test
    },
}

SEQUENCES = {
    "human_lysozyme": "KVFERCELARTLKRLGMDGYRGISLANWMCLAKWESGYNTRATNYNAGDRSTDYGIFQINSRYWCNDGKTPGAVNACHLSCSALLQDNIADAVACAKRVVRDPQGIRAWVAWRNRCQNRDVRQYVQGCGV",
    "ubiquitin": "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG",
    "gfp": "MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLVTTFSYGVQCFSRYPDHMKQHDFFKSAMPEGYVQERTIFFKDDGNYKTRAEVKFEGDTLVNRIELKGIDFKEDGNILGHKLEYNYNSHNVYIMADKQKNGIKVNFKIRHNIEDGSVQLADHYQQNTPIGDGPVLLPDNHYLSTQSALSKDPNEKRDHMVLLEFVTAAGITHGMDELYK",
    "trastuzumab_vh": "EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRYADSVKGRFTISADTSKNTAYLQMNSLRAEDTAVYYCSRWGGDGFYAMDYWGQGTLVTVSS",
}


def api_call(endpoint, method="POST", data=None, timeout=300):
    url = f"{BASE_URL}{endpoint}"
    start = time.time()
    try:
        if method == "POST":
            resp = requests.post(url, json=data, timeout=timeout)
        else:
            resp = requests.get(url, timeout=timeout)
        elapsed = time.time() - start
        try:
            result = resp.json()
        except:
            result = {"raw": resp.text[:2000], "status_code": resp.status_code}
        return result, elapsed
    except Exception as e:
        elapsed = time.time() - start
        return {"error": str(e)}, elapsed


def verify_antibody_design():
    """Task A: Run antibody VH design TWICE, compare outputs."""
    print("\n" + "=" * 70)
    print("TASK A: Antibody VH CDR3 Design — DOUBLE VERIFICATION")
    print("=" * 70)

    runs = []
    for run_num in [1, 2]:
        print(f"\n--- Run {run_num} ---")
        result, elapsed = api_call("/api/antibody-design/generate/", data={
            "model": "transformer",
            "start_seq": "EVQLVESGGGLVQ",
            "cdr3_hydrophobicity": 0.8,
            "cdr3_charge": 0.2,
            "num_sequences": 5,
            "temperature": 0.8,
        })
        print(f"  Time: {elapsed:.2f}s")
        print(f"  Success: {result.get('success')}")
        num_seqs = result.get('num_generated', 0)
        print(f"  Sequences generated: {num_seqs}")
        seqs = result.get('sequences', [])
        for i, s in enumerate(seqs[:5]):
            if isinstance(s, dict):
                seq = s.get('sequence', '')
            else:
                seq = str(s)
            print(f"    Seq {i+1}: len={len(seq)}, first20={seq[:20]}")

        # Also analyze the first generated sequence
        if seqs:
            first_seq = seqs[0].get('sequence', seqs[0]) if isinstance(seqs[0], dict) else str(seqs[0])
            ana_result, ana_time = api_call("/api/antibody-design/analyze/", data={
                "sequence": first_seq,
            })
            print(f"  Analysis time: {ana_time:.2f}s")
            print(f"  Analysis success: {ana_result.get('success')}")
            props = ana_result.get('overall_properties', {})
            print(f"  Overall properties: {json.dumps(props)}")
            cdr3 = ana_result.get('cdr3_properties', {})
            print(f"  CDR3 properties: {json.dumps(cdr3)}")
            cdr_regions = ana_result.get('cdr_regions', {})
            print(f"  CDR regions: {json.dumps(cdr_regions)}")
        else:
            ana_result = {}
            ana_time = 0

        runs.append({
            "run": run_num,
            "generation": result,
            "generation_time": elapsed,
            "analysis": ana_result,
            "analysis_time": ana_time,
        })

    # Comparison
    print("\n--- VERIFICATION ---")
    r1_success = runs[0]['generation'].get('success')
    r2_success = runs[1]['generation'].get('success')
    print(f"  Run 1 success: {r1_success}, Run 2 success: {r2_success}")
    r1_count = runs[0]['generation'].get('num_generated', 0)
    r2_count = runs[1]['generation'].get('num_generated', 0)
    print(f"  Run 1 count: {r1_count}, Run 2 count: {r2_count}")
    print(f"  Consistent: {r1_success == r2_success and r1_count == r2_count}")

    return {"task": "A_antibody_design", "runs": runs, "verified": r1_success and r2_success}


def verify_gfp_analysis():
    """Task B: GFP structure+function+ESM3 — DOUBLE VERIFICATION."""
    print("\n" + "=" * 70)
    print("TASK B: GFP End-to-End Analysis — DOUBLE VERIFICATION")
    print("=" * 70)

    seq = SEQUENCES["gfp"]
    gt = GROUND_TRUTH["gfp_P42212"]

    runs = []
    for run_num in [1, 2]:
        print(f"\n--- Run {run_num} ---")

        # Structure prediction
        print(f"  [1/3] Structure prediction...")
        struct_result, struct_time = api_call("/api/structure-prediction/predict/", data={
            "sequence": seq,
        }, timeout=600)
        plddt = struct_result.get('plddt') or struct_result.get('confidence')
        method = struct_result.get('method', 'unknown')
        print(f"    Method: {method}")
        print(f"    pLDDT: {plddt}")
        print(f"    Time: {struct_time:.2f}s")
        print(f"    Success: {struct_result.get('success')}")

        # Function prediction
        print(f"  [2/3] Function prediction (ESM-2)...")
        func_result, func_time = api_call("/api/function-prediction/analyze/", data={
            "sequence": seq,
            "include_ai_analysis": True,
            "model": "esm2_t36_3B",
        })
        print(f"    Time: {func_time:.2f}s")
        print(f"    Success: {func_result.get('success')}")
        basic = func_result.get('basic_analysis', {})
        if basic:
            print(f"    MW: {basic.get('molecular_weight')}")
            print(f"    pI: {basic.get('isoelectric_point')}")
            print(f"    Instability: {basic.get('instability_index')}")
            ss = basic.get('secondary_structure', {})
            if isinstance(ss, dict):
                print(f"    SS: helix={ss.get('helix',0):.3f}, sheet={ss.get('sheet',0):.3f}, coil={ss.get('coil',0):.3f}")

        # ESM3 analysis
        print(f"  [3/3] ESM3 multimodal analysis...")
        esm3_result, esm3_time = api_call("/api/esm3/analyze/", data={
            "sequence": seq,
        })
        print(f"    Time: {esm3_time:.2f}s")
        print(f"    Success: {esm3_result.get('success')}")
        if esm3_result.get('function_annotations'):
            print(f"    Annotations: {json.dumps(esm3_result['function_annotations'])[:200]}")
        if esm3_result.get('secondary_structure'):
            print(f"    SS from ESM3: {json.dumps(esm3_result['secondary_structure'])[:200]}")

        total_time = struct_time + func_time + esm3_time
        print(f"  Total time: {total_time:.2f}s")

        runs.append({
            "run": run_num,
            "structure": {"plddt": plddt, "method": method, "time": struct_time, "success": struct_result.get('success')},
            "function": {"result": func_result, "time": func_time},
            "esm3": {"result": esm3_result, "time": esm3_time},
            "total_time": total_time,
        })

    # Cross-check with ground truth
    print("\n--- GROUND TRUTH CROSS-CHECK ---")
    print(f"  Known: GFP is a beta-barrel protein (11 strands), PDB 1EMA")
    print(f"  AlphaFold DB pLDDT (our H2H test): {gt['alphafold_db_plddt']}")
    print(f"  ESMFold pLDDT (our H2H test): {gt['esmfold_plddt']}")
    r1_plddt = runs[0]['structure']['plddt']
    r2_plddt = runs[1]['structure']['plddt']
    print(f"  ProteinMind Run 1 pLDDT: {r1_plddt}")
    print(f"  ProteinMind Run 2 pLDDT: {r2_plddt}")
    if r1_plddt and r2_plddt:
        diff = abs(float(r1_plddt) - float(r2_plddt))
        print(f"  pLDDT difference between runs: {diff:.2f}")
        print(f"  Reproducible (diff < 1.0): {diff < 1.0}")

    return {"task": "B_gfp_analysis", "runs": runs, "ground_truth": gt}


def verify_lysozyme_function():
    """Task C: Lysozyme function prediction — DOUBLE VERIFICATION + ExPASy cross-check."""
    print("\n" + "=" * 70)
    print("TASK C: Human Lysozyme Function Prediction — DOUBLE VERIFICATION")
    print("=" * 70)

    seq = SEQUENCES["human_lysozyme"]
    gt = GROUND_TRUTH["human_lysozyme_P61626"]

    runs = []
    for run_num in [1, 2]:
        print(f"\n--- Run {run_num} ---")
        result, elapsed = api_call("/api/function-prediction/analyze/", data={
            "sequence": seq,
            "include_ai_analysis": True,
            "model": "esm2_t36_3B",
        })
        print(f"  Time: {elapsed:.2f}s")
        print(f"  Success: {result.get('success')}")
        basic = result.get('basic_analysis', {})
        if basic:
            mw = basic.get('molecular_weight')
            pi = basic.get('isoelectric_point')
            ii = basic.get('instability_index')
            gravy = basic.get('gravy')
            print(f"  MW: {mw}")
            print(f"  pI: {pi}")
            print(f"  Instability Index: {ii}")
            print(f"  GRAVY: {gravy}")
            aa_comp = basic.get('amino_acid_composition', {})
            ss = basic.get('secondary_structure', {})
            if isinstance(ss, dict):
                print(f"  SS: helix={ss.get('helix',0):.3f}, sheet={ss.get('sheet',0):.3f}, coil={ss.get('coil',0):.3f}")

        preds = result.get('ai_predictions', [])
        if preds:
            print(f"  AI predictions ({len(preds)}):")
            for p in preds:
                if isinstance(p, dict):
                    print(f"    {p.get('function','?')}: {p.get('confidence',0):.3f}")

        runs.append({
            "run": run_num,
            "result": result,
            "time": elapsed,
            "mw": basic.get('molecular_weight') if basic else None,
            "pi": basic.get('isoelectric_point') if basic else None,
            "ii": basic.get('instability_index') if basic else None,
        })

    # Cross-check with ExPASy ground truth
    print("\n--- EXPASY GROUND TRUTH CROSS-CHECK ---")
    print(f"  ExPASy ProtParam reference (UniProt P61626):")
    print(f"    MW: {gt['molecular_weight']} Da")
    print(f"    pI: {gt['isoelectric_point']}")
    print(f"    Instability Index: {gt['instability_index']}")
    print(f"    GRAVY: {gt['gravy']}")

    for i, run in enumerate(runs):
        run_mw = run.get('mw')
        run_pi = run.get('pi')
        run_ii = run.get('ii')
        print(f"\n  Run {i+1} vs ExPASy:")
        if run_mw:
            mw_err = abs(float(run_mw) - gt['molecular_weight']) / gt['molecular_weight'] * 100
            print(f"    MW: {run_mw} vs {gt['molecular_weight']} → error={mw_err:.4f}%")
        if run_pi:
            pi_diff = abs(float(run_pi) - gt['isoelectric_point'])
            print(f"    pI: {run_pi} vs {gt['isoelectric_point']} → diff={pi_diff:.2f}")
        if run_ii:
            ii_diff = abs(float(run_ii) - gt['instability_index'])
            print(f"    II: {run_ii} vs {gt['instability_index']} → diff={ii_diff:.2f}")

    # Check reproducibility
    print("\n--- REPRODUCIBILITY CHECK ---")
    r1_mw = runs[0].get('mw')
    r2_mw = runs[1].get('mw')
    if r1_mw and r2_mw:
        print(f"  MW: Run1={r1_mw}, Run2={r2_mw}, identical={r1_mw == r2_mw}")
    r1_pi = runs[0].get('pi')
    r2_pi = runs[1].get('pi')
    if r1_pi and r2_pi:
        print(f"  pI: Run1={r1_pi}, Run2={r2_pi}, identical={r1_pi == r2_pi}")

    return {"task": "C_lysozyme_function", "runs": runs, "ground_truth": gt}


def verify_ubiquitin_function():
    """Additional: Ubiquitin function prediction for extra verification."""
    print("\n" + "=" * 70)
    print("TASK C-extra: Ubiquitin Function Prediction — DOUBLE VERIFICATION")
    print("=" * 70)

    seq = SEQUENCES["ubiquitin"]
    gt = GROUND_TRUTH["ubiquitin_P0CG48"]

    runs = []
    for run_num in [1, 2]:
        print(f"\n--- Run {run_num} ---")
        result, elapsed = api_call("/api/function-prediction/analyze/", data={
            "sequence": seq,
            "include_ai_analysis": True,
            "model": "esm2_t36_3B",
        })
        print(f"  Time: {elapsed:.2f}s")
        basic = result.get('basic_analysis', {})
        if basic:
            print(f"  MW: {basic.get('molecular_weight')}")
            print(f"  pI: {basic.get('isoelectric_point')}")
            print(f"  II: {basic.get('instability_index')}")

        runs.append({
            "run": run_num,
            "result": result,
            "time": elapsed,
            "mw": basic.get('molecular_weight') if basic else None,
            "pi": basic.get('isoelectric_point') if basic else None,
            "ii": basic.get('instability_index') if basic else None,
        })

    # Cross-check
    print("\n--- EXPASY GROUND TRUTH CROSS-CHECK ---")
    for i, run in enumerate(runs):
        run_mw = run.get('mw')
        print(f"  Run {i+1}:")
        if run_mw:
            mw_err = abs(float(run_mw) - gt['molecular_weight']) / gt['molecular_weight'] * 100
            print(f"    MW: {run_mw} vs {gt['molecular_weight']} → error={mw_err:.4f}%")
        run_pi = run.get('pi')
        if run_pi:
            pi_diff = abs(float(run_pi) - gt['isoelectric_point'])
            print(f"    pI: {run_pi} vs {gt['isoelectric_point']} → diff={pi_diff:.2f}")

    return {"task": "C_extra_ubiquitin", "runs": runs, "ground_truth": gt}


def verify_esmfold_comparison():
    """Re-run ESMFold API call for GFP to double-check our H2H data."""
    print("\n" + "=" * 70)
    print("H2H VERIFICATION: ESMFold API for GFP (238 aa)")
    print("=" * 70)

    seq = SEQUENCES["gfp"]
    runs = []
    for run_num in [1, 2]:
        print(f"\n--- Run {run_num} ---")
        start = time.time()
        try:
            resp = requests.post(
                "https://api.esmatlas.com/foldSequence/v1/pdb/",
                data=seq,
                headers={"Content-Type": "text/plain"},
                timeout=60,
            )
            elapsed = time.time() - start
            print(f"  Status: {resp.status_code}")
            print(f"  Time: {elapsed:.2f}s")

            if resp.status_code == 200:
                pdb_text = resp.text
                # Parse pLDDT from B-factor column
                bfactors = []
                for line in pdb_text.split('\n'):
                    if line.startswith('ATOM') and ' CA ' in line:
                        try:
                            bf = float(line[60:66].strip())
                            bfactors.append(bf)
                        except:
                            pass
                if bfactors:
                    avg_plddt_raw = sum(bfactors) / len(bfactors)
                    # ESMFold returns 0-1 scale in B-factor
                    if avg_plddt_raw < 2.0:
                        avg_plddt = avg_plddt_raw * 100
                        print(f"  Raw B-factor avg: {avg_plddt_raw:.4f} (0-1 scale)")
                        print(f"  pLDDT (×100): {avg_plddt:.1f}")
                    else:
                        avg_plddt = avg_plddt_raw
                        print(f"  pLDDT: {avg_plddt:.1f} (already 0-100 scale)")
                    print(f"  CA atoms: {len(bfactors)}")
                else:
                    avg_plddt = None
                    print(f"  Could not parse B-factors")
            else:
                avg_plddt = None
                elapsed = time.time() - start
                print(f"  Error: {resp.text[:200]}")
        except Exception as e:
            elapsed = time.time() - start
            avg_plddt = None
            print(f"  Exception: {e}")

        runs.append({"run": run_num, "plddt": avg_plddt, "time": elapsed})

    return {"task": "H2H_esmfold_gfp", "runs": runs}


def main():
    print("=" * 70)
    print("DOUBLE VERIFICATION EXPERIMENTS")
    print(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("Policy: ALL results must be real, reproducible, cross-checked")
    print("=" * 70)

    all_results = {
        "timestamp": datetime.now().isoformat(),
        "verification_policy": "Each experiment run twice. Results cross-checked against UniProt/ExPASy ground truth.",
        "experiments": {},
    }

    all_results["experiments"]["A_antibody"] = verify_antibody_design()
    all_results["experiments"]["B_gfp"] = verify_gfp_analysis()
    all_results["experiments"]["C_lysozyme"] = verify_lysozyme_function()
    all_results["experiments"]["C_ubiquitin"] = verify_ubiquitin_function()
    all_results["experiments"]["H2H_esmfold"] = verify_esmfold_comparison()

    # Save
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    outfile = os.path.join(RESULTS_DIR, f"verified_experiments_{ts}.json")
    with open(outfile, "w") as f:
        json.dump(all_results, f, indent=2, default=str, ensure_ascii=False)
    print(f"\n\nResults saved to: {outfile}")


if __name__ == "__main__":
    main()
