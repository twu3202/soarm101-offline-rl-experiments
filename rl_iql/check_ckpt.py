import sys, torch
p = sys.argv[1] if len(sys.argv) > 1 else r"D:\soarm101\rl_iql\runs\iql_state_v1_500k\iql_step0300000.pt"
ckpt = torch.load(p, map_location="cpu", weights_only=False)
h = ckpt["history"]
print(f"ckpt step = {ckpt['step']}")
print("\nEval over time:")
for s, mse, mae in zip(h["eval_step"], h["eval_mse_norm"], h["eval_mae_raw"]):
    print(f"  step {s:>7}: MSE_norm={mse:.5f}  MAE_raw={mae:.3f}")
best_i = min(range(len(h["eval_mse_norm"])), key=lambda i: h["eval_mse_norm"][i])
print(f"\nBest MSE: {h['eval_mse_norm'][best_i]:.5f} @ step {h['eval_step'][best_i]}")
print(f"Last MSE: {h['eval_mse_norm'][-1]:.5f} @ step {h['eval_step'][-1]}")
print(f"Δ from best to last: +{(h['eval_mse_norm'][-1]-h['eval_mse_norm'][best_i])/h['eval_mse_norm'][best_i]*100:.1f}%")
