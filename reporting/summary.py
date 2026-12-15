import numpy as np

METHOD_LABEL = {"adversarial": "Ours, adv.", "plain": "Ours, plain",
                "single_ae": "Single autoencoder",
                "pca_recon": "PCA reconstruction", "knn": "kNN"}
FEATURE_LABEL = {"appearance": "Appearance", "motion": "Motion", "fused": "Fused"}


def fmt(ms, nd=4):
    return "nan" if np.isnan(ms[0]) else f"{ms[0]:.{nd}f}±{ms[1]:.{nd}f}"


def reference_features(results, cfg):
    return "fused" if "fused" in results else cfg.feature_modes[0]


def print_summary(results, gt, cfg):
    print(f"\n{'=' * 78}\nSUMMARY ({cfg.dataset}, mean ± std over {len(cfg.seeds)} seeds)\n{'=' * 78}")
    feats = list(results)
    methods = [m for m in results[feats[0]] if not m.startswith("_")]

    print("\nMicro AUC of all detectors on the same features")
    print(f"{'Method':<22}" + "".join(f"{FEATURE_LABEL[f]:>18}" for f in feats))
    for m in methods:
        print(f"{METHOD_LABEL[m]:<22}" + "".join(
            f"{fmt(results[f][m]['mean_std']['auc'], 3) if m in results[f] else '--':>18}"
            for f in feats))

    ref = reference_features(results, cfg)
    r = results[ref]
    if "adversarial" in r and "plain" in r:
        print(f"\nMain results ({ref} features)")
        print(f"{'Metric':<12}{'Adversarial':>20}{'Plain':>20}{'Delta':>10}")
        for k, lab in [("auc", "Micro AUC"), ("macro_auc", "Macro AUC"),
                       ("pr_auc", "PR-AUC"), ("eer", "EER")]:
            a, p = r["adversarial"]["mean_std"][k], r["plain"]["mean_std"][k]
            print(f"{lab:<12}{fmt(a):>20}{fmt(p):>20}{a[0] - p[0]:>+10.4f}")

        print(f"\nPer-video AUC ({ref} features, mean over seeds; nan = single-class video)")
        print(f"{'Video':<12}{'Prev. %':>9}{'Adv.':>10}{'Plain':>10}{'Delta':>10}")
        for n in sorted(r["adversarial"]["per_seq_auc"]):
            a, p = r["adversarial"]["per_seq_auc"][n], r["plain"]["per_seq_auc"].get(n, np.nan)
            prev = 100 * float(np.mean(gt[n]))
            print(f"{n:<12}{prev:>9.1f}{a:>10.4f}{p:>10.4f}{a - p:>+10.4f}")
        print(f"{'Macro AUC':<12}{'':>9}{r['adversarial']['mean_std']['macro_auc'][0]:>10.4f}"
              f"{r['plain']['mean_std']['macro_auc'][0]:>10.4f}")

    if "adversarial" in r:
        a = r["adversarial"]
        print(f"\nEfficiency ({ref} features)")
        print(f"  Trainable parameters : {a['params'] / 1e6:.2f} M")
        print(f"  Minibatches / epoch  : {a['minibatches_per_epoch']}  (epochs: {cfg.epochs})")
        print(f"  Training time / seed : {a['train_time_mean_s']:.2f} ± {a['train_time_std_s']:.2f} s "
              f"(total {sum(a['train_time_s']) / 60:.2f} min for {len(cfg.seeds)} seeds)")
        if "speed" in a:
            s = a["speed"]
            print(f"  Frozen ResNet-18     : {s['resnet_params'] / 1e6:.2f} M (not trained)")
            print(f"  Detector throughput  : {s['windows_per_s']:.0f} windows/s")
            print(f"  Pipeline FPS         : {s['fps_e2e']:.1f} "
                  f"(conservative, T/S windows charged per frame: {s['fps_e2e_conservative']:.1f})")
            print(f"  Feature-extraction share of per-frame time: {100 * s['feature_share']:.1f}%")
