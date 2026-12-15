# Quick 40-step SMAClite run

After stopping the larger sweep, this check used exactly 15 additional episodes. It started with the existing 100% collective team from the 14-step study (training seed 0), then continued training all three Marines on 10 full-health Baneling episodes at 40 steps and $\gamma=0.98$. It used two batches of five episodes for the updates. Only the entropy objective guided training. The team then played five held-out 40-step episodes without further updates.

In all five held-out episodes, the Baneling detonated by step six. The Marines shot it down in zero episodes. Two Marines survived in four episodes, and one survived in the other. The Baneling also detonated in all ten training episodes. This is a check on one short fine-tune from an existing policy. Five held-out episodes give little information about rare successes or what a longer training run could learn.

[All 15 episodes](episodes.csv) · [Held-out replay](held-out-replay.mp4) · [Reproduction script](../../quick40.py) · [Fine-tuned policy](policy.pt)
