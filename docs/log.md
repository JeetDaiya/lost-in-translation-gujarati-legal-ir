# Work log

Newest first. One entry per task: what changed, why, and how it was checked.

## 2026-12-01 (popularity prior)
- **Popularity prior on the CF pipeline: plan written first, script written, run once (local, about 1 minute); pass rule YES, and the gain was much larger than guessed.** Proposed by me as the cheapest idea for more points, the user said "Try this". Plan row "Popularity prior (PP)" in `docs/decisions.md` before any code. New `scripts/popularity_prior_study.py` -> `results/popularity_prior.md`: prior = log(1 + train-label count) from `qrels_train.txt` (asserts that it holds exactly 6,465 queries / 14,057 labels and no dev or test id), z-scored over the 50 candidates, score = 0.5 first stage + 0.5 re-ranker (z-scored) + lambda * prior, lambda chosen on dev (0.4); lambda = 0 reproduces the CF pipeline (0.4893 / 0.4863 / 0.4495, asserted). Test nDCG@10 R / A / B 0.5322 / 0.5257 / 0.4911 (+8.8% / +8.1% / +9.2%, Holm 3e-05 each; PP2 6 of 6). The 50 candidates ranked by the prior alone give 0.4190 / 0.4246 / 0.4085 (family R 0.4873, above the CF pipeline), so much of the score is the label distribution. Two expectations did not hold (gain size, dev lambda); one held. Docs updated: `decisions.md` (PP row outcome), `results.md` (new section before the 2x2 attribution), `how_to_run.md`. Nothing committed. The headline pipeline stays the CF pipeline without the prior; the prior is reported separately.

## 2026-12-01 (2x2 attribution result)
- **The attribution scoring was run by the user on their own Kaggle account (T4 x2, about 2 h 45 min in all, F0S1 alone 60 min; the GPUs slowed from about 78 to about 38 pairs/s per GPU for long stretches, the user suspects throttling, the scores are not affected) and analysed: both pass rules YES.** `attribution_scores.zip` (from Downloads) was unzipped into `data/processed/attrib_out/` (git-ignored, holds F1S0, F0S1, F0S0 and logs), then `../venv/bin/python scripts/attribution_study.py` wrote `results/attribution.md`. The early check of the weights gave a maximum difference of 0.0039 to the earlier scores (Kaggle had transformers 5.20.2, not the pinned 4.x; no effect). Result: F0S0 0.2266, F0S1 0.3784, F1S0 0.3467, F1S1 0.4649 on R; the sorter step (+0.1518) is larger than the finder step (+0.1201), interaction -0.0336; all 18 tests significant after Holm. Expectation 1 (finder gives the larger share) did not hold; the other three held. Docs updated: `decisions.md` (plan row outcome), `results.md` (new section), `how_to_run.md` (status). Nothing committed.

## 2026-11-30 (pipeline with the combined first stage, Colab result)
- **The Colab scoring was run by the user (8 score files, all sets) and analysed: pass rule YES.** The zip `cf_out-...zip` from Downloads was unzipped into `data/processed/cf_out/` (git-ignored), then `../venv/bin/python scripts/cf_pipeline_study.py` (about 11 s) wrote `results/cf_pipeline.md`. The script's checks passed (new pipeline w = 0.5 and 0.4649 / 0.4596 / 0.3789 reproduced; CF first stage alone reproduced C2 0.3680 / 0.3665 / 0.3469; candidates and scores aligned). Result: test nDCG@10 R 0.4649 -> 0.4893 (+5.3%), A 0.4596 -> 0.4863 (+5.8%), B 0.3789 -> 0.4495 (+18.6%), Holm 3e-05 each; CP2 6 of 6 significant; language gap 18.5% -> 8.1%; Hit@1 on B 27.5 -> 35.6%; hand-written 40: A 0.4713, B 0.2883. All three written expectations held. Docs updated: `decisions.md` (CP row outcome), `results.md` (new section before "Whole pipeline before and after"), `how_to_run.md` (status). Nothing committed. Not separated: the effect of C2's averaging versus D-MIX-ALL alone.

## 2026-11-30 (pipeline with the combined first stage, Colab build)
- **Built everything for scoring the C2 candidates with the fine-tuned re-ranker on Colab (user's choice: full run, one T4, free); the scoring itself is NOT run.** Plan row first in `docs/decisions.md` ("Pipeline with the combined first stage (CP)", families CP1 and CP2, pass rule, expectations). New: `notebooks/cf_rerank_colab.ipynb` (5 code cells: install, Drive and files, a 1,000-pair check against the earlier scores that stops if the difference is above 0.1 and prints the speed, the full run, a list of the output; sets in the order hand A/B, dev and test A, B, then R; scores go straight to Drive and finished sets are skipped, so it survives a disconnect; estimate about 2.2 h, not measured on Colab), upload folder `~/Desktop/colab_upload_cf/` outside the repo (1.1 GB: `code/` the 4 scripts of the attribution run, `cf_cands/` 9 files, `s1_model/` the epoch-2 weights, `s1_check/` 2 small files, and a copy of the notebook), `scripts/cf_pipeline_study.py` (local, 11 s -> `results/cf_pipeline.md`: dev rule for w, CP1 and CP2 with Holm, Hit@k, language gap, hand-written 40). Checked: the folder's code and weights are byte-identical to the attribution upload; every notebook code cell compiles; the study script gives change 0.0000 on stand-in files and reproduces the combination study's first-stage numbers on the real C2 candidates (synthetic scores); `.gitignore` has `data/processed/cf_out/`. Not done: the Colab run (the user uploads the folder and runs it).

## 2026-11-30 (combining first-stage models, fusing paths A and B)
- **Two local studies, built and run by two parallel agents on the user's request; plan rows written in `docs/decisions.md` before the agents started, and the agents wrote only their own script and result file (the docs were updated by the main assistant).** (1) **CF** `scripts/combine_first_stage.py` -> `results/combine_first_stage.md` (14 s): averaging the scores of D-EN-ALL, D-MIX-ALL and D-GU-ALL (dev chose all three, C2). Pass rule YES: B 0.2752 -> 0.3469 (+26.1%), R +6.2%, A +5.9%, all Holm 3e-05; R@50 0.751 -> 0.807 on B; but most of the gain is D-MIX-ALL alone (B 0.3363). Top-50 candidates of C2 written to `data/processed/cf_cands/` (new, git-ignored). (2) **FU** `scripts/fuse_paths.py` -> `results/fuse_paths.md` (6 s): mixing the scores of path A and path B. Pass rule NO: against A alone +0.0000 (E, dev chose l = 0) and +1.2% (M, Holm 0.453); RRF no better. Checked by me: both scripts re-run and give the same headline numbers; E alone and l = 0 / 1 reproduce the D-EN-ALL ensemble numbers exactly (0.3467 / 0.3462 / 0.2752); no existing script was changed. Written into `docs/decisions.md` (outcomes in both plan rows) and `docs/results.md` (two new sections). The pipeline effect of C2 (with the re-ranker) is not measured.

## 2026-11-30 (Hit@1 and Hit@5)
- **Added Hit@1 and Hit@5 (share of questions with a correct statute in the top 1 / top 5) for the old and the new pipeline, at the user's suggestion.** Plan row written in `docs/decisions.md` first. New `scripts/hit_at_k.py` (8 s, no model, no GPU) reads the saved pipeline candidates and scores, reproduces the dev rule for the blend weight (stops if it is not 0.4 / 0.5) and counts `ir_measures` `Success@k`; `scripts/evaluate.py` was NOT edited (it would have changed every earlier results file). Output `results/hit_at_k.md`. New pipeline, all 836: Hit@1 / Hit@5 = 37.9 / 67.7 (R), 36.0 / 66.3 (A), 27.5 / 57.2 (B); old pipeline 14.5 / 40.1, 16.0 / 39.1, 12.8 / 33.6. Hand-written 40, new pipeline: A 35.0 / 70.0, B 20.0 / 45.0. Written into `docs/results.md`. Not covered: the plain embedding models (D-EN-ALL, D-GU-ALL, D-MIX-ALL); that needs a search over their vectors and was not asked for.

## 2026-11-30 (plan 2 stage B results)
- **Plan 2 stage B finished on Kaggle (about 7.3 h wall-clock) and was scored; the pass rule is YES.** The user downloaded `finetune_all_gu_results.zip` (168 files, six model folders, six train-info files, `chosen_epochs.json` = `{"gu": 2, "mix": 5}`, logs); I unzipped it into `data/processed/enc_ft_all_gu/` and ran `python scripts/finetune_all_gu_study.py` (40 s) -> `results/finetune_all_gu.md`. Checks passed: pairs 14,057 / 28,114, 220 / 440 steps per epoch, warmup 110 / 220, same train-ID hash as D-EN-ALL, D-EN-ALL reproduces 0.3389 / 0.3349 / 0.2687 / 0.2151. Result: on path B (all 836) D-GU-ALL 0.3146 and D-MIX-ALL 0.3224 against D-EN-ALL 0.2687 (+17.1%, +20.0%, Holm 3e-05); D-MIX-ALL vs D-GU-ALL not significant (Holm 0.226); D-GU-ALL loses a little on R and A (-4.9%, -4.4%), D-MIX-ALL does not; gap R to B 20.7% -> 2.4% / 5.8%. Hand-written 40: D-GU-ALL gains +0.0016 against +0.0897 on the machine translations, D-MIX-ALL +0.0473 against +0.0732 (translation style). Written into `docs/decisions.md` (plan 2 row, outcome and expectation check) and `docs/results.md` (new section).

## 2026-11-30 (plan 2 study script)
- **`scripts/finetune_all_gu_study.py` written and tested while stage B waits in the Kaggle queue (about two hours so far).** It implements GA1 to GA4 and the pass rule of the plan 2 row exactly as written there (D-GU-ALL and D-MIX-ALL against D-EN-ALL, path B on all 836, family and non-family queries, and R and A for the English-cost question; a separate Holm per family), plus the descriptive parts of earlier studies (headline, language gap, recall, c128t, seed spread, dev, the 40 hand-written queries with the gain on H next to the gain on MT, micro and macro F1 with k chosen on dev for path B). It stops if the pairs, steps, warmup and epochs differ from the plan, if the three models used different train questions, or if D-EN-ALL does not reproduce `results/finetune_all.md`. Tested on stand-in data (the real stage B files do not exist yet): D-GU-ALL = a copy of the D-EN-ALL folders, D-MIX-ALL = the D-EN folders of the first study, run with `--skip-plan-check`: the copy gave a change of exactly 0 with p = 1, the other model a significant drop, the pass rule printed NO, all tables were written (74 seconds). The stand-in numbers are not results and were not written to `results/`. Not run: the real study (needs `finetune_all_gu_results.zip` unzipped into `data/processed/enc_ft_all_gu/`).

## 2026-11-30 (2x2 attribution, build)
- **2x2 attribution (finder x sorter): everything that can be built without a GPU is built; the scoring is for a teammate's Kaggle account.** The user said they can start the scoring in another Kaggle account, which keeps their own quota (13 h 7 m left of 30 h, stage B of plan 2 needs about 8 h). New: `scripts/attrib_candidates.py` (the untuned gte's top-50 candidates in `data/processed/attrib_f0/`; the three test rows reproduce the recorded untuned baseline within the 0.001 tolerance (largest gap 0.0005, on R): 0.1984 / 0.2015 / 0.1748 against 0.1989 / 0.2014 / 0.1746; recall at 50 on R is 0.533, against 0.804 for the D-EN-ALL candidates), `scripts/attribution_study.py` (the families AT1 to AT3 of the plan; run on synthetic scores with a known answer: finder and sorter effects came out in the right direction, the decomposition adds up exactly, one nDCG value matched an independent calculation, 1 minute run time; no real result exists yet), `notebooks/attribution_kaggle.ipynb` (scores the cells F1S0, F0S1, F0S0, three sets per GPU; checks its weights against the earlier scores first) and the upload folder `~/Desktop/kaggle_upload_attrib/` (code 4 files, `attrib_f0`, `attrib_f1`, `s1_model` with the epoch-2 weights, `s1_check`; 1.2 GB). Checked: the S1 model folder rebuilt from the recovered weights reproduces the saved epoch-2 scores on 3 queries (CPU, largest difference 0.0097, same top-10 order); the notebook's folder check passes against the local upload folder; all code cells parse. Not run: the Kaggle scoring and the study on real scores. `.gitignore` got `data/processed/attrib_f0/` and `data/processed/attrib_out/`.

## 2026-11-30 (plan 2 stage A)
- **Plan 2 stage A finished on Kaggle and scored: D-GU-ALL gets 2 epochs, D-MIX-ALL gets 5 for stage B.** The user downloaded `enc_dev_all_gu.zip` (55 MB, 10 epoch folders plus two info files) and I unzipped it into `data/processed/enc_dev_all_gu/`. `python scripts/finetune_epochs.py --suffix=-ALL --only gu mix --enc-dir data/processed/enc_dev_all_gu --out results/finetune_epochs_all_gu.md` applied the rule fixed in advance (best mean dev nDCG@10 over R, A, B; a tie goes to fewer epochs). Mean dev nDCG@10, untuned 0.1970: D-GU-ALL epochs 1 to 5 = 0.2994, 0.3323, 0.3252, 0.3292, 0.3304 (chosen 2); D-MIX-ALL = 0.3169, 0.3343, 0.3415, 0.3385, 0.3497 (chosen 5, the last epoch tried, so it may still be improving). On dev path B at the chosen epochs: D-GU-ALL 0.3228, D-MIX-ALL 0.3340, against 0.2651 for D-EN-ALL at its chosen epoch (dev, one seed; not a test result). Steps per epoch were 220 and 440 as planned. The untuned dev numbers in the Kaggle files match the earlier Colab ones within 0.001. `CHOSEN = {"gu": 2, "mix": 5}` written into `notebooks/finetune_all_gu_stageB_kaggle.ipynb` (JSON still valid; the notebook's own load balancing puts two D-MIX-ALL seeds on GPU 0 and one D-MIX-ALL plus three D-GU-ALL seeds on GPU 1). Not run: stage B, the study script for GA1 to GA4.

## 2026-11-29 (plan 2 data cleanup)
- **Question-mark loops in the Gujarati translations found by the team's sample reading and cleaned in the merge (user chose Option 2).** The user reported a sample row that was mostly question marks. In the 20 random samples I could not find one (0 to 4 '?' each, equal to the English count), so I scanned all 6,465 rows: **11 rows** have at least 5 more '?' than their English question (7 family from the earlier translation, 4 non-family), 8 of them with a loop of exactly 200 question marks (the translator's length limit), the worst `train-0177` (13,389 characters, 97% '?'; its English source is already mostly '?' because the original ILSIC data lost non-English characters). Dev and test English queries have no mostly-'?' text. The merge's stuck-output check only looked for dots and repeated words, so it missed this. Fix: `scripts/train_gu_all.py --merge` collapses every run of 4 or more '?' to one '?' and prints the changed rows: **13 rows** (the 8 with a loop, and 5 where a short '????' copied from the English source was shortened by 3 to 5 characters); the three remaining of the 11 have only 5 to 7 single '?' and stay. Translation files unchanged. **How checked:** no run of 4 or more '?' is left in the merged file; ids (6,465, unique) and pair counts unchanged (`finetune_pairs.py --scope all`: 14,057 / 14,057 / 28,114); `train-0177` is now 807 characters; the copy in `~/Desktop/kaggle_upload/data/` is identical to `data/processed/queries_train_all_gu.tsv`. Open: the sample sheet's y/n column is still empty. `decisions.md` (plan 2 status) updated. Nothing committed.

## 2026-11-29 (plan 2 translation)
- **Plan 2: the 4,081 non-family train questions are translated to Gujarati, checked and merged.** Colab T4 (IndicTrans2 1B, beams 5, `--no-cache`); the user's Colab compute ran out in the middle of the run and the output file first looked missing on Drive (it appeared later: Drive syncs late). Files seen on the way: partial snapshots of 2,688, 2,736 and 3,584 questions (each an exact prefix of the id list), then the complete file of 4,081; the final file agrees with the first 2,688 translations (0 differences). The run time was not recorded. `python scripts/train_gu_all.py --merge`: checks 1 to 3 passed (exactly the 4,081 ids, none twice, none empty, no text equal to a dev or test query in English or Gujarati); reported: Latin-letter share median 0.000 and none over 0.5 (the family translation: 0.000), stuck output 0 (family 0), length ratio median 1.01 (10th to 90th percentile 0.92 to 1.11; family 1.03, 0.94 to 1.11). The five most Latin-heavy texts (0.14 to 0.32) contain web links that were kept as they are, not untranslated sentences. Wrote `data/processed/queries_train_all_gu.tsv` (6,465 rows) and `nonfamily_gu_sample.tsv` (20 random translations for the team to read; the y/n column is still empty). `python scripts/finetune_pairs.py --scope all`: all checks passed, 14,057 pairs for en and gu, 28,114 for mix, 535 distinct statutes, as planned. **Not done yet:** the team's reading of the 20 samples, adding `queries_train_all_gu.tsv` to the Kaggle Dataset, stage A and B on Kaggle, the study script (GA1 to GA4). Nothing committed.

## 2026-11-29 (pipeline comparison)
- **Whole pipeline before and after fine-tuning: plan written, paired test run (local, 10 s).** The user asked how to compare the untrained pipeline with the fine-tuned one and whether the different blend weights (60/40 before, 50/50 now) matter. Plan row in `decisions.md` (2026-11-29, "Whole pipeline before and after fine-tuning"): old = untuned gte c128t, top 100, untrained re-ranker, blend; new = D-EN-ALL ensemble, whole statute, top 50, fine-tuned re-ranker epoch 2, blend; **each pipeline's w is chosen on its own dev curve by the same rule** (old 0.4, new 0.5; a stronger re-ranker earns a larger share, so this is not an inconsistency; the script recomputes both and stops if they differ from the plan). New `scripts/pipeline_compare.py` -> `results/pipeline_compare.md`. **Result:** HC1 (all 836 test queries) nDCG@10 R 0.2409 to 0.4649 (+0.2240, +93.0%), A 0.2417 to 0.4596 (+90.2%), B 0.2030 to 0.3789 (+86.7%), all Holm 3e-05, pass rule YES; HC2: family +45% to +54%, non-family +122% to +126%, 6 of 6 Holm 6e-05. Relative gap R to B: old first stage 14.6%, old blend 15.8%, new first stage 20.6%, new blend 18.5% (English-only training widened it). **How checked:** the old-pipeline rows reproduce `rerank_fusion.md` (0.2409 / 0.2417 / 0.2030) and the new-pipeline rows `rerank_ft.md` (0.4649 / 0.4596 / 0.3789); candidates and query ids of each score file are asserted equal to the candidate files. **Not answered by this test:** which part (finder, sorter, setup) caused the gain; the 2x2 attribution on Kaggle needs its own plan row first. Note: the fine-tuned re-ranker's weights were not saved by the notebook (only scores), so scoring the fine-tuned re-ranker on other candidates needs the weights from the Kaggle Output or a retraining. Nothing committed.

## 2026-11-29 (re-ranker results)
- **Fine-tuned re-ranker (English version): Kaggle run finished and scored; the blend with the first stage gains +34%, the re-ranker alone does not beat the first stage.** The commit run (T4 x2) trained `BAAI/bge-reranker-v2-m3` for 2 epochs (809 steps each, 12.5 s per step, 20,275 s, peak 12.5 GB; mean training loss 1.189 then 0.849), scored dev for both epochs (about 1,320 s per dev path on one GPU) and test and the 40 hand-written queries with the chosen epoch only. Dev, mean nDCG@10 over R, A, B: first stage 0.3218, re-ranker alone epoch 1 0.2873, **epoch 2 0.3308 (chosen)**; blend weight **w = 0.5** (dev 0.4342). The zip was unzipped into `data/processed/rerank_ft_out/`; `python scripts/rerank_ft_study.py` (10 s; it asserts that its epoch equals the notebook's, which held) wrote `results/rerank_ft.md`. **Test, all 836 queries, nDCG@10 R / A / B:** first stage (D-EN-ALL, 3-seed ensemble) 0.3467 / 0.3462 / 0.2752; re-ranker alone 0.3442 / 0.3395 / 0.2884; **blend 0.4649 / 0.4596 / 0.3789**. RF1 (alone vs first stage): -0.7%, -1.9%, +4.8%, none significant (Holm 1, 1, 0.95), pass rule NO. RF2 (blend vs first stage): +34.1%, +32.7%, +37.7%, all Holm 3e-05, pass rule YES. RF3 (blend vs alone): +35%, +35%, +31%, Holm 3e-05. RF4: family and non-family queries all gain (+31% to +39%, Holm < 1e-4). R@10 on R 0.491 to 0.609, on B 0.425 to 0.530. Language gap R to B (relative): first stage 20.6%, alone 16.2%, blend 18.5%. Hand-written 40 (descriptive, n = 40): B first stage 0.1711, blend 0.2589; A 0.3288 and 0.4264. **Expectations before the run:** the +0.01 to +0.03 blend gain was wrong by a factor of 4 to 10; the claim that hand-written B would not gain was wrong in the descriptive numbers. **How checked:** the first-stage rows reproduce the candidate export (test R 0.3467 / A 0.3462 / B 0.2752); the notebook's epoch equals the script's; dev and test blend numbers agree (dev R 0.4627, test R 0.4649), so the weight chosen on dev did not overfit visibly. **Caveats:** one seed; only epochs 1 and 2 tried, and epoch 2 won clearly, so a longer run might be better; K = 50 caps recall at about 0.80; the negatives come from the untuned gte; train and test share 98% of their statutes, so both models can learn popular statutes; the plain reading of the gain is that two different kinds of model (a vector model and a model that reads query and statute together) make different mistakes, which we did not test. Docs updated: `decisions.md` (status and outcome), `results.md`, `how_to_run.md`. Zip deleted after checking that every file in it was extracted with a matching size. Nothing committed.

## 2026-11-29 (re-ranker)
- **Fine-tuning the re-ranker (English version): plan written, code and notebook built and tested locally; nothing run on a GPU.** The user asked to do this while the Gujarati translation runs (and to use a teammate's Kaggle account for the later Gujarati training). The plan row (`decisions.md`, 2026-11-29): `BAAI/bge-reranker-v2-m3` trained as a cross-encoder on the 6,465 train questions (1 relevant + 7 wrong statutes per group, the wrong ones from the untuned gte's top 30 because D-EN-ALL has seen these questions), epochs 1 or 2 chosen on dev, blend weight chosen on dev, first stage = D-EN-ALL ensemble of 3 seeds top 50; families RF1 to RF4, two pass rules and the expectations fixed before any run. New: `scripts/rerank_ft_candidates.py` (run: 8 candidate sets in `data/processed/rerank_ft/`; first-stage nDCG@10 test R 0.3467, A 0.3462, B 0.2752; ensemble above the single-seed means 0.3389 / 0.3349 / 0.2687, which reproduce `results/finetune_all.md`), `scripts/rerank_finetune.py` (mine, train, score, choose), `notebooks/rerank_ft_kaggle.ipynb` (one commit run), `scripts/rerank_ft_study.py` (RF1 to RF4; writes `results/rerank_ft.md`). **How checked:** the whole-statute format has 572 vectors for 567 statutes (S194 and S204 have several pieces; rule best handles it; my first assertion was too strict and was corrected); the nDCG code in `rerank_finetune.py` equals `ir_measures` to 2e-16 on the zero-shot dev scores; the negative pool excludes all relevant statutes (random-vector test); a tiny random XLM-R model with the real tokenizer ran the training loop on CPU (loss 2.079 = ln 8 at the start, as it should be), saved an fp16 checkpoint, and scored 40 queries x 50 candidates (median pair 537 tokens, as in `results/reranker_lengths.md`); the study script ran on synthetic scores (first-stage numbers equal the exported ones). The real speed and memory are unknown until the smoke test on Kaggle. Files copied to `~/Desktop/kaggle_upload/` (`code/` and a new `rerank_ft/`); `.gitignore` covers the new data folders. Nothing committed.

## 2026-11-29 (plan 2)
- **Plan 2 of "more training data" approved by the user and written down; translation not started.** The plan row is in `decisions.md` (2026-11-29): translate the 4,081 non-family train questions to Gujarati with the same recipe as the family ones (IndicTrans2 1B, beams 5, Colab), check them, then train D-GU-ALL and D-MIX-ALL with the recipe of plan 1; families GA1 to GA4, the pass rule and the expectations are fixed before any translation. New: `scripts/train_gu_all.py` (`--ids` writes `data/processed/nonfamily_train_ids.txt`, 4,081 ids, run; `--merge` checks the translation and writes `queries_train_all_gu.tsv` and a sample of 20 for the team to read; not run yet, no translation exists), `notebooks/NonFamily_Train_Translator.ipynb` (a copy of the family translation notebook with the other id list and output name; the user chose a separate notebook so the family one stays as it was run). **How checked:** the id script asserts 6,465 train, 2,384 family and 4,081 non-family ids. `how_to_run.md` has the steps. The training notebooks are also written: `notebooks/finetune_all_gu_stageA_kaggle.ipynb` (D-GU-ALL on GPU 0 and D-MIX-ALL on GPU 1, seed 42, 5 epochs, dev encoding of all ten epochs) and `finetune_all_gu_stageB_kaggle.ipynb` (3 seeds each, `CHOSEN = {"gu": k, "mix": k}`, cost-balanced over the two GPUs); both made from the D-EN-ALL notebooks and checked for syntax only (not run). `finetune_pairs.py` now prints the Gujarati and mixed pair counts for scope all once `queries_train_all_gu.tsv` exists. **Dry run:** with a fake translation in a scratch folder (the real data untouched) `train_gu_all.py --merge` passed checks 1 to 3, flagged the fake text in checks 4 and 6 as intended, and `finetune_pairs.py --scope all` gave 14,057 (gu), 28,114 (mix) pairs and 535 statutes. Nothing committed.

## 2026-11-29
- **D-EN-ALL (plan 1 of "more training data") finished: stage B run on Kaggle, scored locally, results documented.** Stage B (commit run) trained seeds 42, 43, 44 for 2 epochs on all 6,465 English train questions (14,057 pairs, 535 statutes; 220 steps per epoch and warmup 110 as planned for all three seeds; 2,640 to 2,825 s per run, peak 10.3 GB) and encoded test, dev and the hand-written queries (whole-statute and c128t; English and Gujarati statutes) into `data/processed/enc_ft_all/` (unzipped from `finetune_all_results.zip`). New `scripts/finetune_all_study.py` (about 30 s) compares D-EN-ALL with D-EN and the untuned gte (both from the first study's files in `enc_ft/`); `results/finetune_all.md`. **Result:** pass rule YES: all 836 test queries, nDCG@10 untuned 0.1987, D-EN 0.2426, D-EN-ALL **0.3389** on R (A 0.3349, B 0.2687, E 0.2151); D-EN-ALL vs D-EN +0.0964 on R (Holm 3e-05); all 13 comparisons of FA1 to FA4 significant after Holm. Non-family queries +61% on R as expected; **the expectation of little gain on the family queries was wrong** (+13% on R, +20% on B, Holm 3e-05). R@100 on R 0.904 (untuned 0.644). The relative language gap R to B grew (11.7% untuned, 20.7% D-EN-ALL) because only English questions were used. Micro / macro F1 at k=4: 18.26 / 18.09 (paper's SBERT 9.02 / 9.19). Hand-written 40 on B: 0.1807 (untuned 0.1710, D-EN 0.1377). **How checked:** the script asserts that D-EN reproduces the first study's family numbers (0.2796 / 0.2729 / 0.2114 / 0.1969), that the untuned gte reproduces 0.1989-level numbers within 0.001 (all 836 R 0.1987), that each run's steps per epoch equal the expected 220, and that the query ids of every vector file match the qrels. Docs updated: `decisions.md` (plan row status and outcome against the pre-written expectations), `results.md`, `how_to_run.md`. Nothing committed. Plan 2 (translation of 4,081 questions to Gujarati) NOT started; needs the user's approval and its own plan row first.

## 2026-11-28 (more data)
- **Plan for more training data written; plan 1 (D-EN-ALL) code and notebooks ready, nothing run on a GPU.** After the first study the question was whether the other 4,081 train questions would help. A read-only count showed that the share of the test questions' correct statutes that occur in the training pairs is 82.3% (836 test queries) with family-only training and 97.9% with all train questions (family queries 97.1% to 98.2%, non-family 68.4% to 97.6%): so more data should help most outside the family subset, and probably little on the family queries. Leakage check on all 6,465 train queries: 0 ids and 0 texts shared with dev or test (4 repeated texts inside train). The plan (`decisions.md`, 2026-11-28): **plan 1** = D-EN-ALL, English only, the same recipe, epochs chosen on dev, 3 seeds, families FA1 to FA4 and a pass rule written before any run; **plan 2** = translating the 4,081 non-family train questions to Gujarati and training D-GU-ALL and D-MIX-ALL, only after the user's approval (not started). Code: `scripts/finetune_pairs.py` and `scripts/finetune_embed.py` got `--scope {family,all}` (default unchanged; the family check gives the same train-ID hash as the first study); `scripts/finetune_epochs.py` got `--suffix` and `--only`; four notebooks now exist (`finetune_stageA/B_kaggle.ipynb` for the first study, `finetune_all_stageA/B_kaggle.ipynb` for D-EN-ALL). **How checked:** py_compile of the three scripts, the pair checks for both scopes, a syntax check of every notebook cell, the data-cell check run locally against the upload folder; the training itself cannot run here (no GPU), so the stage A notebook starts with a smoke test. **Stage A of D-EN-ALL finished (Kaggle commit run, seed 42):** 220 steps per epoch as expected, warmup 110, 124 minutes for 5 epochs (about 25 minutes per epoch, slower than the estimate of 15), peak memory 11.0 GB. Dev (826 queries, whole-statute, mean nDCG@10 over R, A, B; untuned 0.1970): epoch 1 0.2980, **epoch 2 0.3196**, epoch 3 0.3192, epoch 4 0.3115, epoch 5 0.3107; chosen by the rule: **2 epochs** (`results/finetune_epochs_all.md`). For comparison the family-only D-EN had 0.2307 at its chosen epoch (seed 42, dev): R 0.3544 against 0.2481, A 0.3394 against 0.2455, B 0.2651 against 0.1984. This is dev, one seed, and the test comparison (FA1 to FA4) is still to be run. Bug found in my own instructions: `--suffix -ALL` is read by argparse as a flag; it must be written `--suffix=-ALL` (fixed in the docs and the notebooks). Nothing committed.

## 2026-11-28 (F1)
- **Micro and macro F1 at top k, in the ILSIC paper's way: plan written, script run, results documented.** At the user's request (after another session suggested it) the paper's evaluation was read by a fetch agent from the arXiv HTML version: top-k prediction per query, k chosen on validation ("best performance", metric not stated), k = 5 / 3 / 6 for BM25 / SBERT / SAILER, macro and micro P, R, F1 in table 3. The paper gives no formulas, so the macro definition was read from its table (macro P = micro P for the three fixed-k models, which holds only for a per-query average; micro F1 = harmonic mean of micro P and R, checked on all three rows); a second macro over statutes was added. The plan, the definitions, the k rule (best micro F1 on dev, per model, path R) and the user's answers (as per the paper, same macro, all paths, no significance test) were written into `docs/decisions.md` before any number. New `scripts/f1_study.py` (4 seconds) writes `results/f1_study.md`. **Check:** our BM25 test runs scored at the paper's k = 5 give macro P = micro P (5.14), as the paper's table does; their F1 (6.99 / 6.77) is higher than the paper's BM25 (3.84 / 3.81), so BM25 settings or masking differ. **Result (836 test queries, path R, k from dev):** untuned gte 9.77 micro F1 (k = 2), D-EN 13.49, D-GU 13.57, D-MIX 13.25 (k = 3, 3, 4); the paper's SBERT 9.02, its LLMs 31 to 34 micro; macro F1 10.08, 13.37, 13.41, 12.80. See `docs/results.md`. Nothing committed.

## 2026-11-28
- **Embedding fine-tuning finished: stage B run, evaluation script written and run, results documented.** Stage B (Kaggle commit run, 2 x T4) trained seeds 42, 43 and 44 of D-EN (2 epochs), D-GU (2) and D-MIX (1), each 20 to 22 minutes, and encoded the nine models plus the untuned gte (test, dev and hand-written queries; whole-statute and c128t formats; English and Gujarati statutes). Every run did the expected steps per epoch (104, D-MIX 208) with warmup 52 (104) steps: read from the nine `info.json` files. `finetune_results.zip` was unzipped to `data/processed/enc_ft/` (git-ignored). New `scripts/finetune_study.py` (about 35 seconds): searches the vectors with a matrix product and best-chunk-per-statute, per-query nDCG@10 and R@10/50/100 with ir_measures, mean over the 3 seeds, paired randomisation test (100,000 sign flips, seed 0) and a separate Holm per family as fixed in `decisions.md`: FT1 (12), FT2 (3), FT3 (9), FT4 (9); descriptive tables for the language gap, recall, all-836 and c128t numbers, seed spread, dev and the 40 hand-written queries. Written to `results/finetune.md`. **Check:** the Colab-encoded untuned vectors searched by this script reproduce the earlier numbers (largest difference 0.0005, 12 cells), and the Kaggle-encoded untuned gte differs from them by at most 0.0007. **Result (family 323, whole-statute):** fine-tuning helps R (+27% to +33%) and A (+20% to +26%) for all three models and B for D-GU (+32%) and D-MIX (+29%), not significantly for D-EN on B (+10%) or any model on E; Gujarati training beats English-only training on B (Holm 0.00003, 0.00004), so both pass rules are met; D-EN widens the R-B gap (12.6% to 24.4% of R). **Caveat found by the hand-written check:** on the 40 hand-written Gujarati queries the fine-tuned models score lower than untuned on B (descriptive, n = 40), so the B gain may be partly translation style. Details in `docs/results.md`. Nothing committed.

## 2026-11-27
- **Embedding fine-tuning: the first stage-A run was discarded, the script and notebooks were corrected, stage A is re-run (nothing chosen from run 1).** The first stage-A run (seed 42, 5 epochs, three models, Kaggle) finished, but the Kaggle session timed out before the vectors were downloaded and `/kaggle/working` was wiped, so the user re-ran it and downloaded `enc_dev.zip`. Reading its saved `info.json` showed that every epoch had **104 steps** (D-MIX 208), not the 703 (1,406) of the earlier count: the batches were plain random batches of 64 and `NO_DUPLICATES` had not taken effect (498A has 703 pairs, which cannot fit into 104 batches with at most one each). The warmup was also computed from the wrong step count: 352 steps out of 520 (about 3.4 epochs of slow start) instead of 10% of the run. `scripts/finetune_epochs.py` had already produced a dev table from this run (epochs D-EN 2, D-GU 4, D-MIX 2; mean dev nDCG@10 about 0.23 to 0.24 against 0.197 untuned), but the run was **discarded because the recipe was wrong, not because of its scores**; the table is kept in `results/finetune_epochs_run1_discarded.md` and nothing was chosen from it (choosing the better of two runs would be selection on dev). Changes: `scripts/finetune_embed.py` no longer uses `NO_DUPLICATES` and no longer counts batches from a separate data loader; warmup = 10% of a 5-epoch run counted in steps (52 for D-EN and D-GU, 104 for D-MIX) whatever the number of epochs, so the epoch-k checkpoint equals a k-epoch run; it compares the real steps per epoch with the expected ones and warns on a mismatch; `info.json` now records `steps_per_epoch_expected` and the plain-batch setting. The single interactive notebook was replaced by two **commit-run** notebooks, `notebooks/finetune_stageA_kaggle.ipynb` and `finetune_stageB_kaggle.ipynb` (Save Version > Save & Run All runs on Kaggle's side, so a closed browser or a timeout cannot wipe the work; stage B reads the chosen seed-42 epoch from the stage A output). They check that the Dataset holds the corrected script, and stage A runs a smoke test first. `docs/decisions.md` (the 2026-11-26 row, correction of 2026-11-27) and `docs/how_to_run.md` were updated. **How checked:** py_compile of the script and a syntax check of all notebook cells; the data cell and the script-version check were run locally against the upload folder; arithmetic: ceil(6647/64) = 104 steps, 10% of 5 epochs = 52 warmup steps (D-MIX 208 and 104); the training itself cannot be run locally (no GPU, no sentence-transformers), so the stage A notebook starts with a smoke test. First-run timing, useful for planning: 35 min per 5 epochs for D-EN and D-GU (4.0 s per step), 84 min for D-MIX (4.8 s per step), peak memory 12.2 GB.
- **Stage A re-run (corrected recipe) finished; epochs chosen on dev.** Kaggle commit run, seed 42, transformers 5.20.2 / sentence-transformers 5.7.0: 104 steps per epoch for D-EN and D-GU (208 for D-MIX) as expected, warmup 52 steps (104), 51 / 52 / 105 minutes for the 5 epochs, peak GPU memory 11.6 / 11.6 / 10.9 GB. `scripts/finetune_epochs.py` on the 15 epoch checkpoints (dev, whole-statute search, mean nDCG@10 over R, A, B; untuned gte 0.1970, the same on Kaggle and on Colab: R 0.2118 / 0.2109): **D-EN epoch 2 (0.2307), D-GU epoch 2 (0.2420), D-MIX epoch 1 (0.2279)**; written to `results/finetune_epochs.md`. Chosen by the rule fixed on 2026-11-26 (a tie goes to fewer epochs: D-MIX epoch 1 0.2279 against epoch 4 0.2276). The curves are flat (epochs differ by 0.003 to 0.01), so the epoch is not sharply determined by one seed; stage B uses seeds 43 and 44 with `CHOSEN = {"en": 2, "gu": 2, "mix": 1}`. Dev path B: D-GU 0.2168, D-MIX 0.1998, D-EN 0.1984, untuned 0.1754. This is dev, one seed: no test number exists yet. Kaggle's Output of the stage A commit run held only `enc_dev.zip`, not the 15 checkpoints, so the first stage B notebook (which read the seed-42 model from the stage A output) stopped at its lookup cell after 22 seconds. Fix: `notebooks/finetune_stageB_kaggle.ipynb` now trains seeds 42, 43 and 44 itself (nine runs shared over the two GPUs by a simple load plan: five runs on one GPU, four on the other), needs only the Dataset as input, and `docs/how_to_run.md` and `decisions.md` say so. Estimated about 21 minutes per run, 2.5 to 3 hours with the encoding.

## 2026-11-26
- **Embedding fine-tuning (gte-multilingual-base): plan fixed, pair builder and checks written, nothing trained.** After the zero-shot re-ranker failed, the team chose to fine-tune the first-stage embedding instead (D-EN, D-GU, D-MIX; compute on Kaggle, 2 x T4). A pasted draft plan was reviewed against the repo and changed in eight places: wrong file names fixed (`queries_train_family_gu.tsv`, `scripts/dense.py`); `NO_DUPLICATES` batching uses only about 56% of the pairs per epoch (simulation), so 5 epochs with a constant learning rate and the epoch picked on dev; two search formats (whole statute = headline, c128t); the 40 hand-written queries as a real-Gujarati check; the E path is untrained; 3 seeds; R@50 computed in the new script instead of editing `evaluate.py`; families and pass rules written in advance. The full plan is the 2026-11-26 row in `decisions.md`. New: `scripts/finetune_pairs.py` (standard library only; builds the pairs and runs the checks). Checked: `python scripts/finetune_pairs.py` -> all checks passed (2,384 train IDs, same set in English and Gujarati, no overlap with dev or test by ID or by query text); 6,647 pairs for D-EN and D-GU, 13,294 for D-MIX, 306 distinct statutes, most frequent S258 (703), S28 (581), S153 (562). Baseline reference (untuned gte, whole statute, test, family 323 / all 836): nDCG@10 R 0.2200 / 0.1989, A 0.2275 / 0.2014, B 0.1915 / 0.1746, E 0.1808 / 0.1596; R@50 R 0.683 / 0.533, A 0.680 / 0.531, B 0.644 / 0.496, E 0.656 / 0.512 (computed from `runs/dense_gte_*_test.txt`, matches the earlier reports). Then the code was written (not yet run on a GPU; this machine has none and no sentence-transformers): `scripts/finetune_embed.py` (one run = one variant + one seed; saves an fp16 sentence-transformers folder per epoch with search length 8,192; counts the real steps per epoch before training and sets the warmup to 10% of them; `--smoke` = 10 steps + save, reload and cosine check; `--gpu` is applied before torch loads so two runs can use the two GPUs), `scripts/encode_chunks.py` (only added: opt-in `--model-path` + `--tag`, and the query sets `hand_gu`, `hand_gu2en`; default behaviour unchanged), `scripts/finetune_epochs.py` (stage A: picks the epochs per model on dev by the rule in `decisions.md`), `notebooks/finetune_kaggle.ipynb` (28 cells, outputs cleared), a Kaggle section in `how_to_run.md`, `.gitignore` entries (`data/processed/enc_dev/`, `enc_ft/`, `models/`). Checked locally: all three scripts compile; the data half of `finetune_embed.py` runs and passes the checks; `finetune_epochs.py` was run on a fake stage-A folder built from the untuned gte vectors and reproduces the dev baselines of the prefix study exactly (R 0.2109, A 0.2041, B 0.1759, whole-statute); the notebook code cells parse. **Kaggle smoke test (user ran it, 2026-11-26):** first failed with "Attempting to unscale FP16 gradients" (gte's model code loads fp16 weights; fixed with `model.float()` after loading), then PASSED: trains under transformers 5.x (the notebook's `<5` pin did not take effect on Kaggle; versions are recorded in each `info.json`), 5.7 s per full batch of 64, 10.3 GB peak, saved model reloads with cosine 1.000 and search length 8,192. It also showed that my claim that `NO_DUPLICATES` drops 44% of the pairs was wrong: the library yields smaller batches until all pairs are used (703 steps per epoch for D-EN/D-GU, 1,406 for D-MIX, mean batch size 9.5); `decisions.md` was corrected before any stage A run, and the script now reports the real batch sizes (the first version printed a wrong `677%`). A later session failed with "model type `gte` ... not recognized": the pinned `transformers<5` of cell 1 had replaced Kaggle's recent transformers (the architecture is built in now); cell 1 now only prints the versions and never pins, and the notebook also encodes the UNTUNED gte in the same Kaggle environment (dev in stage A, everything in stage B) so that fine-tuned and baseline vectors come from identical library versions; `finetune_epochs.py` shows both baselines side by side. **Was not tested before the smoke test:** anything that needs the GPU libraries (training under `transformers>=4.51,<5`, fp16 with gte's own model code, the `NO_DUPLICATES` step count, the save and reload of a remote-code model); the Kaggle smoke test covers these. Not written yet: `finetune_study.py` (the test-side evaluation, FT1 to FT4), written after stage A.

## 2026-11-19
- **Re-ranker study: run, result written up, and the follow-up fusion (F9).** The user ran `notebooks/rerank_colab.ipynb` on a Colab T4 (all seven sets, 83,600 pairs per test set, 1,981 s for test R and 2,346 s for test E, 42 and 36 pairs per second) and downloaded `rerank_out/`; the seven `scores_<set>.npz` files were copied one level up into `data/processed/rerank/` (git-ignored). `python scripts/rerank_study.py` -> `results/rerank_study.md`. **Result: zero-shot `bge-reranker-v2-m3` makes every strategy worse**: test nDCG@10 R 0.2228 to 0.1984, A 0.2225 to 0.2049, B 0.1903 to 0.1482, E 0.1756 to 0.1500, all four significant after Holm (wrong direction; test A is marginal, Holm 0.049); dev R 0.2257 to 0.1834, A 0.2184 to 0.1845, B 0.1837 to 0.1373; **F8 NOT CONFIRMED by the rule written in advance (0 of 3 positive)**. The language gap grows (R to B 14.6% before, 25.3% after). Nothing in the plan was changed after seeing the scores. Checked before calling it a real result: the first-stage numbers are reproduced exactly; scores have no NaN or zero values (about -11 to +6); only 15 test-E pairs hit the 2,048 cap and 1 to 3 queries were cut; rank correlation between re-ranker and first-stage order is about 0.3 to 0.4 (looked at once for R and E, not saved); on test R the relevant statutes sit slightly lower after re-ranking (mean rank 23.9 to 26.1, median 13 to 17; one-off check, not saved). Not checked: fp16 against fp32, other models, why it loses (only guesses are in [results.md](results.md)).
  **Follow-up F9 (exploratory, planned in `decisions.md` before it was run, after seeing F7 and F8):** `scripts/rerank_fusion.py` -> `results/rerank_fusion.md`. It mixes the saved first-stage and re-ranker scores: a blend (per-query z-scores, weight chosen on dev: 0.4, curve from 0.2093 at 0 to 0.2252 at 0.4 and 0.1684 at 1) and RRF (k = 60). Test: the blend improves all four strategies by +6.6% to +9.0%, all significant after Holm (8 comparisons together); RRF +4.9% to +7.7%, two of four significant. On dev, RRF gave no gain for R (0.2258 against 0.2257). The blend with w = 0 equals the first stage exactly (the script asserts this on dev R). The language gap does not shrink after the blend (R to B 15.7%, R to E 20.6%). Only a lead: chosen after seeing the first result, one re-ranker, one first stage.
  Docs: `decisions.md` (the "DRAFT" label removed from the plan row; new outcome and F9 row), [results.md](results.md) (new section "Re-ranker study", plus a line in the notes for the report), [how_to_run.md](how_to_run.md) (the copy step and step 4). Nothing committed. Next phase, not yet planned: fine-tuning a re-ranker on the train queries.
- **Re-ranker study: input lengths measured and plan drafted (nothing run).** The team wants to try re-rankers on the Gujarati pipeline, zero-shot first and fine-tuning later. Candidates compared from their model cards: `bge-reranker-v2-m3`, `jina-reranker-v2-base-multilingual` and `jina-reranker-v3` / `v3.5` (listwise), `ContextualAI/ctxl-rerank-v2-instruct-multilingual-1b`; Jev (a hosted paid API) was looked at and dropped. Decision: **only `bge-reranker-v2-m3`** for now. `python scripts/reranker_lengths.py` (new, downloads two tokenizers only) -> `results/reranker_lengths.md`: queries are never chunked; with the XLM-R tokenizer a pair of query + header + 512 statute tokens is rarely over 1,024 tokens (4 to 9%), but the Qwen tokenizer used by the Jina models makes Gujarati about 4 times longer (median Gujarati query 1,082 tokens, 83% of Gujarati statutes over 512), which is why they were left out. Plan, comparison families (F7 test 4, F8 dev 3) and the pass rule written into `decisions.md` as a **draft** before any code or run. Then, after the team confirmed the plan, the code was written (nothing run on a GPU yet): `scripts/rerank_candidates.py` (local; exported the gte c128t top 100 for test R, A, B, E and dev R, A, B plus the statute texts into the git-ignored `data/processed/rerank/`; **the first-stage nDCG@10 reproduce the prefix-study numbers exactly**: test 0.2228, 0.2225, 0.1903, 0.1756, dev 0.2257, 0.2184, 0.1837), `scripts/rerank_bge.py` (Colab scoring, resumable per set, with a 20-query speed test), `notebooks/rerank_colab.ipynb`, `scripts/rerank_study.py` (analysis, F7 and F8 as declared). Checked locally: the pair format equals the tokenizer's own pair format, batches respect the token budget, scores line up with candidates, the 2,048 cap holds (stub model), and the analysis with an identity score file gives exactly the first-stage numbers (made-up score files are not committed). Steps in [how_to_run.md](how_to_run.md). Not done: the real scoring on Colab and the results.

## 2026-11-18
- **Prefix study: run.** Colab part 2 (English arms c128n and c128h for 4 models; dev queries for gte) and part 3 (Gujarati statutes with the Gujarati label, 4 models) done by the user; `data/processed/enc/` now has them (chunk counts as expected: 3,609 English and 4,189 Gujarati pieces, none over any model's limit).
  `python scripts/prefix_study.py` -> `results/prefix_study.md` (about 10 to 15 minutes). Results in [results.md](results.md) ("Prefix study"): F4 13 of 24 significant, and **which part helps depends on the model** (e5: name, bge-m3: title, gte: both; my written guess "name at least as much as title" was right only for e5);
  **F5 (dev replication, gte): NOT CONFIRMED by the rule written in advance** (all three positive, +7.0%, +7.0%, +4.4%, but Holm 0.056, 0.056, 0.24; about half the test gain); F6 (Gujarati statutes, E): all four models better (+6% to +19%), 2 of 4 significant (e5-large, gte). Exploratory (74 comparisons, own Holm, no claims): the label strongly beats no label at the same piece size on dev (+13% to +16%), so it mostly repairs the damage of cutting.
  Nothing in the plan was changed after seeing results. The language gap does not shrink. Checked: encoder summaries per model; the study script's checks (same IDs in every query set, 836 / 826 queries); the verdict line comes from the pre-declared rule in code, not from my reading.
  Not done: dev check for models other than gte; a pre-declared test of the label on other data; correcting the Gujarati titles or statute texts.
- **Prefix study: Gujarati headers translated and checked.** IndicTrans2-1B translated the 644 header strings on Colab (89 s, 0 stuck sentences; first attempt failed on the gated-model 403, fixed on the Hugging Face side). `make_headers.py gu` found no missing, non-Gujarati or repeated outputs; no title has English words left. The user read the 77 Act names: 7 had a wrong meaning and were corrected by hand (list and reasons in `decisions.md` and in `CORRECTIONS` in `scripts/make_headers.py`); titles were left as the machine made them (a hand check of only some would favour those statutes; one known error: S311 "Mischief" came out as "ગેરમાર્ગે દોરનારું"). `statute_prefix_gu.tsv` built (567 rows). The Colab encoding and the analysis were done afterwards (entry above).
- **Prefix study: code and plan prepared (before any run).** Follow-up to the chunk study's best lead (the Act name and title in front of every 128-token piece). Plan written into `decisions.md` before any encoding:
  F4 which part helps (name only / title only vs none; 4 models x R, A, B = 24), F5 replication on the 826 dev queries (gte, c128t vs limit; pass rule fixed in advance), F6 the same prefix on the Gujarati statutes
  (E, 4 models), the rest exploratory. New: `scripts/make_headers.py` (en: 644 short strings to translate = 77 Act names + 567 titles, dash/colon removed; gu: checks the translation and builds `statute_prefix_gu.tsv`),
  `scripts/prefix_study.py` (local analysis -> `results/prefix_study.md`), `notebooks/prefix_study_colab.ipynb` (translate headers, encode), and `scripts/encode_chunks.py` extended (configs c128n and c128h, Gujarati c128t from the prefix file,
  dev query sets via `--queries`; settings of existing English files unchanged, so they are not re-encoded). Decided with the user: IndicTrans2 for the 77 Act names (the user spot-checks them) and for the 567 titles; dev check for gte only.
  Checked: `make_headers.py en` (644 records, no empty title) and its `gu` stage on a fake translation (files removed afterwards); `prefix_study.py` end to end on a synthetic tree (gte only, noisy copies of real vectors for the new arms, random dev
  queries): runs, F5 correctly reports not confirmed on noise; the fake Chroma collections were deleted (all `enc_*` collections, rebuildable, were removed with them). The Colab steps have not run.
- **Chunk study on the Gujarati pipeline: run.** Vectors encoded on Colab (T4) with `scripts/encode_chunks.py` for gte, bge-m3, e5-large and e5-base (21 files per model, 272 MB in `data/processed/enc/`, git-ignored),
  then `python scripts/chunk_study.py` locally -> `results/chunk_study.md` (94 comparisons; F1 0 of 16, F2 0 of 6, F3 7 of 32 significant after Holm within the family; 27 of 94 in the last block, which is exploratory).
  Plain-words summary in [results.md](results.md) ("Chunk study"). Main points: cutting at the model limit changes nothing; 128-token pieces hurt e5; 256-token pieces help bge-m3 on B; top-2 is safer than best for small pieces;
  putting the Act name and title in front of each piece helps most (gte +0.026 to +0.038; English statutes only, exploratory); the language gap stays in every configuration.
  Plan, families and rules had been written into `decisions.md` before the vectors existed (title arm and R/E/top-2 extras marked exploratory there).
  Built earlier the same day: `scripts/encode_chunks.py`, `notebooks/encode_chunks_colab.ipynb`, `scripts/chunk_study.py`, `add_collection` in `scripts/vector_store.py`, an optional `overlap` argument in `dense.py`'s `chunk_text` (default unchanged);
  tested before the Colab run with a whitespace tokenizer (sizes, overlap, last piece reaches the end) and on a synthetic tree of random vectors (nothing significant after Holm, as noise should give).
  Checked: encoder summaries (`info.json`) show the expected chunk counts (English limit 572 / 1,111 as in the 2026-10-14 runs, c128 3,609, c256 1,900); bge-m3 and gte at the limit reproduce the published runs to 4 decimals;
  every query set has the same 836 IDs. First run stopped on my own check: it required the query vectors in sorted-ID order, but the Gujarati files are in another row order; vectors are matched to IDs (`_ids.txt`), so I
  changed the check to "same 836 IDs" (no result existed before the fix). A few limit pieces are 1 token over the limit (re-tokenising a cut piece), as in the old runs. Not done: the title arm for Gujarati statutes;
  a pre-declared test of titled pieces against the published runs; the second run's output files were not compared with the first (the first produced none).
- **ChromaDB + chunk aggregation experiment (local, English, 2026-10-14 vectors).** New `scripts/vector_store.py` (builds persistent Chroma collections in `data/processed/chroma/`, git-ignored:
  cosine and inner-product variants per model, with `statute_id` metadata; `chunk_scores` and `statute_ranking` with the four rules), `scripts/chroma_equivalence.py` (-> `results/chroma_equivalence.md`, writes
  `runs/chroma_<model>_en_test.txt`, not committed), `scripts/chunk_aggregation.py` (-> `results/chunk_aggregation.md`). `chromadb` 1.5.9 installed into `../venv` (the user ran the install).
  The plan, the pass criterion and the rules were written into `decisions.md` before running. Results in `results.md` ("ChromaDB and chunk aggregation"): Chroma matches exact numpy (top 10 identical for all 836 queries);
  with the pre-declared cosine setting e5-large **fails** the 0.001 criterion on the family subset (0.0026) because of unit-length scaling, so an inner-product variant was added afterwards (marked as such) that matches
  the saved runs to 4 decimals. Top-2 mean beats best chunk for e5-large (+4.3%) and bge-large (+9.1%), Holm-significant; the RRF sum is far worse. The equivalence script asserts that two Chroma searches give identical scores, and the
  aggregation script asserts that its best-chunk baseline equals the saved run (nDCG@10 to 4 decimals). The output files of a second full re-run were not diffed. Gujarati queries, gte and the chunk-size study were done later the same day (next entry up). Branch `chroma-chunking-experiment`.

## 2026-11-17
- **Hand-written Gujarati set cleaned and prepared.** `data/processed/hand_trans_gu.tsv` (the team's 40 hand translations):
  removed a repeated header line (old line 22) and recomputed `Word_Count` from the Gujarati text (it held the English counts); the
  IDs, topics and Gujarati text are unchanged. Checked: 40 distinct IDs, same IDs/topics as `handtrans_sample.tsv`, all Gujarati script,
  none empty. Checked the masking question: the sample's English text is the raw text, but raw = masked for all 40 (only 20 of the 836
  test queries differ), so the hand and machine versions translate the same English.
- **New:** `scripts/make_hand_queries.py` (-> `queries_hand_gu.tsv`, `hand_test_ids.txt`, with checks), `notebooks/dense_colab_hand.ipynb`
  (translate to English with IndicTrans2-1B, then 12 runs: 4 models × A, B, E), `scripts/evaluate_hand.py` (28 confirmatory comparisons,
  Holm over the 28, plus 14 exploratory gte fusions; writes `results/dense_hand_queries.md`). The comparison list was fixed in
  `decisions.md` before any H run existed. Checked `evaluate_hand.py` on temporary dummy runs (built from existing runs, deleted
  afterwards): it runs end to end, identical inputs give change 0, p = 1 and the same fusion on both sides.
- **Hand-written runs done and evaluated** (the team ran `dense_colab_hand.ipynb` on Colab and copied the 12 runs `runs/dense_*_hand_*` back; each has 4,000 lines =
  40 queries × 100). `python scripts/evaluate_hand.py` -> `results/dense_hand_queries.md`. Results in `results.md` ("Hand-written Gujarati queries"):
  hand-written is lower than machine-made in all 12 cells (average A −6.9%, B −17.6%, E −24.8%), but after Holm over the 28 pre-declared tests only one passes
  (e5-base B vs English, Holm 0.013); no H-vs-MT difference is proven. A stays the most robust strategy. A power estimate says about 95 (B), 70 (E) and 260 (A)
  queries would be needed to prove the drops (minimums). `queries_hand_gu2en.tsv` (the Colab back-translation of the 40 hand-written queries) was copied into
  `data/processed/` afterwards (40 rows, same IDs as `hand_test_ids.txt`). The first translation attempt failed because IndicTrans2-1B is a gated
  Hugging Face model (403, the account used had no access); the team sorted that out themselves and the A runs then completed.

## 2026-11-14
- **Holm correction added.** New `scripts/holm.py` (`holm_adjust`, self-test with the glossary example). Every report in
  `evaluate_gap.py` gets a `p (Holm)` column (adjusted over all comparisons in the report × 3 subsets), and both fusion grids print
  `Holm` next to each p (adjusted over their 96 p-values). Raw p-values are unchanged: checked by dropping the new column and comparing
  with the old result files (only the method paragraph differs). Colab not needed. Result: all-queries language gaps and the
  translate-the-query fix survive; every family-only gap, "E helps bge-m3", "gte is the best English model" (only vs e5-large holds) and
  **every fusion gain** do not; in the grids 0 positive cells survive (25 negative cells do, fusion with a weak run hurts).
  Summary in `results.md` ("What survives the Holm correction"). Decision row in `decisions.md` updated (it first said "no correction").

- **Fusion with A, and fusions tested against English.** `scripts/fusion_grid.py` takes an optional `A` argument: the same 4 × 4
  grid with the back-translated runs (`dense_*_gu2en_1B`) instead of B → `results/dense_fusion_grid_A.md` (no saved A+E runs, so
  no diagonal check; in-memory only). Both grids (A and B) now also test every cell against gte on English queries
  (`dense_gte_en_masked_spacefix`, the best English run), which closes the earlier "not tested" gap. Result: **no B+E and no A+E
  fusion beats English gte** (best nominal cells: family bge-m3 E + e5-large A +10.7% p≈0.08, B +4.7% p≈0.46; all +0.4% p≈0.89
  at best). Where A+E beats both inputs, the A input is weak (bge-m3 E + e5-base A all +9.7% p≈0.0015) and the fusion is still below
  A-gte. The earlier impression that the best fusion beat English came from comparing with the weaker English runs. Checked: the
  B grid still reproduces the four saved diagonal runs (rank and score columns); the B tables are unchanged apart from the
  new English table and header wording; tie order changes an A cell by 0.0010 on average, at most 0.0024.
- **Notebook cells for the missing gte rows.** `notebooks/dense_colab_gu_statutes.ipynb`: `run_dense` now takes `queries_file`
  and `fix_spacing`; new cells 10 and 11 run gte-multilingual-base on English queries (`queries_test_masked.tsv`, `--fix-spacing`)
  → `dense_gte_en_masked_spacefix` (R) and on back-translated queries (`queries_test_gu2en.tsv`) → `dense_gte_gu2en_1B` (A), both
  against the English statutes, with the same settings as the bge-m3/e5-large runs in `dense_colab_main_model.ipynb`. Needs
  `scripts/text_norm.py` and the two query files on Drive. Checked: the notebook loads as valid JSON with unique cell ids.
- **gte English (R) and back-translated (A) runs added and scored.** Colab runs copied to `runs/`
  (`dense_gte_en_masked_spacefix`, `dense_gte_gu2en_1B`, 836 queries × 100 lines each; metadata matches the other gte runs:
  8,192 tokens, 0 queries cut, 2 statutes cut, `--fix-spacing` only on the English run). Added `R2-gte`, `A2-gte`, `B1-gte` to
  `RUNS_MAIN` in `evaluate_gap.py` with 9 new pairs, and `R2-gte` vs `E-gte` to the gustat report (main report: 23 comparisons;
  the gustat method text no longer says gte has no English run). Result (nDCG@10 family / all): R2-gte 0.2200 / 0.1989, A2-gte 0.2275 /
  0.2014, B1-gte 0.1915 / 0.1746. Gujarati costs gte −13.0% (family, p≈0.004) and −12.2% (all, p<1e-4), the same size as bge-m3;
  back-translating the queries recovers it (A vs English p≈0.20 / 0.53). gte is the best English run on all queries (p≤0.005 against
  the other three). I had guessed the gap would be small; it is not. E-gte vs English: −17.8% family (p≈0.003), −19.8% all
  (p<1e-5). Checked: `--report dense`, the default report and `--report fusion` unchanged by this edit (`git diff results`
  shows only `dense_main_models.md` and `dense_gu_statutes.md`).

## 2026-11-13
- **Fusion (strategy C) of B and E, with the full 4 × 4 grid.** Added `scripts/fuse.py` (Reciprocal Rank Fusion, k=60, standard
  library only, top 100; not tuned), `scripts/fusion_grid.py` (all 16 B-run × E-run fusions in memory, only tables saved →
  `results/dense_fusion_grid.md`) and `evaluate_gap.py --report fusion` → `results/dense_fusion.md` (selected fusions against their
  inputs). Fused runs in `runs/fuse_*_test.txt`: B+E for each of e5-base, e5-large, bge-m3, gte; E-m3 + B1-gte; and two controls
  (B1-m3 + B1-gte, E-m3 + E-gte). Result (nDCG@10, gain over the better input): **same-model B+E never beats the better run**
  (all 8 diagonal tests p ≥ 0.075). Some mixed-model cells do: family bge-m3 E + e5-large B +10.8% (p≈0.01), e5-large E + bge-m3 B
  +11.5% (p≈0.038); all bge-m3 E + gte B +8.8% (p≈0.0055), gte E + bge-m3 B +7.2% (p≈0.028). Fusing with a clearly weaker run
  **hurts** (e5-base's E with e5-large's or gte's B: −10.8% / −13.8% on family). Averages over diagonal vs the 12 mixed cells are not
  consistent across subsets (family −0.8% vs +1.8%, all +2.5% vs −0.1%), so "mixing models helps" holds for similar-strength pairs, not
  in general. The controls show most of the E-m3 + B1-gte gain is model diversity, not B+E.
  **A scoring bug was found and fixed on the way.** RRF gives exact score ties (mirrored ranks), and `ir_measures` orders by the score
  column, not the rank column, and keeps scores in single precision, so the saved files and the evaluation disagreed on tie order
  (bge-m3 same-model fusion family nDCG@10 0.1939 vs 0.1975 depending only on that). `fuse.py` now writes strictly decreasing scores
  (steps of ≥1e-6, order unchanged; ties ordered by statute id), and `fusion_grid.py` checks that the saved files score identically by
  rank column and by score column. The numbers I first reported for the fusion were slightly off; corrected ones: E-m3 + B1-gte
  (F-m3gte) family 0.2207 (was 0.2185), all 0.1899 (was 0.1889); bge-m3 same-model F family 0.1975 (was 0.1937); controls 0.2163 / 0.1937
  family. No conclusion changed. Tie order still moves a cell by 0.0017 on average (max 0.0049, family), so smaller differences are not
  meaningful.
  Checked: every fused file has 836 queries × 100 lines, scores strictly decrease with rank on all 585,200 lines, a re-run gives
  byte-identical files, the 4 diagonal grid cells equal the saved fused runs by both scoring paths, the older reports (`dense`, `main`,
  `gustat`, default) still reproduce. **Not done:** dev-set confirmation (no dev Gujarati runs), fusion with A, weighted fusion, BM25.
  Caveats: 108 paired tests without correction; the same-translator caveat of E; R@100 not reported.
- **Gujarati queries vs Gujarati statutes (strategy E) run and evaluated; gte-multilingual-base added.** Run on Colab
  with `notebooks/dense_colab_gu_statutes.ipynb`: E for e5-base, e5-large, bge-m3 and `Alibaba-NLP/gte-multilingual-base`
  (`dense_{e5base,e5large,bgem3,gte}_gu_gustat_test.txt`), plus `dense_gte_gu` (gte, Gujarati vs English statutes) as a
  check that gte handles Gujarati. Added `evaluate_gap.py --report gustat` → `results/dense_gu_statutes.md` (13 comparisons
  × 3 subsets, truncation table). Result (nDCG@10, family 323 / all 836), E compared with B1 (same queries, English
  statutes): e5-base 0.1873 → 0.1504 (**−19.7%, p≈0.003**) / −10.5% (p≈0.06); e5-large −19.3% (**p≈0.003**) / −8.3% (p≈0.09);
  **bge-m3 0.1760 → 0.2080 (+18.2%, p≈0.01)** / +5.1% (p≈0.25); gte −5.6% (p≈0.31) / −8.6% (p≈0.026). So translating the
  statutes helped only bge-m3. With bge-m3, Gujarati→Gujarati is not significantly different from English (family
  0.2080 vs 0.2001, p≈0.51; all 0.1692 vs 0.1799, p≈0.12). For the 512-token e5 models E is much worse than English
  (−32% / −22% on family): the Gujarati statutes are longer, so 182 of 567 are cut (153 in English) and 512 tokens covers less
  of each; bge-m3 and gte cut only 2. But gte also reads whole statutes and does not gain, so truncation is not the whole
  story and the reason bge-m3 gains is untested. **gte check passed:** B1-gte (Gujarati vs English statutes) is 0.1915 family
  / 0.1746 all, the best on all queries of the four models (vs e5-base p<1e-5, e5-large p<0.001, bge-m3 +7.8% p≈0.10). There
  was no English run for gte at that point (added 2026-11-14, see above).
  Checked: all five new run files have 836 queries × 100 lines and no conflict markers; the existing run files are
  unchanged (`git diff runs` empty); `--report dense`, `--report main` and the default report still reproduce byte for
  byte; the R1u check passes. **Not checked:** I did not run anything on Colab myself, and gte's settings come from its
  truncation file. Caveats: queries and statutes come from the same translator (IndicTrans2 1B), so a gain from E may
  partly be matching style; no chunking; 39 paired tests with no multiple-comparison correction; R@100 not in this report.
  Not done: BM25 on Gujarati (R0, E), fusion (C), gte on English and back-translated queries.
- **bge-m3 and e5-large language-gap runs (PR #7) evaluated and documented.** PR #7 (`dense-bgem3-e5large`,
  merged into main) added six Colab runs and `notebooks/dense_colab_main_model.ipynb` but no docs, results or
  evaluation, so this entry and the matching `results.md`, `decisions.md`, `how_to_run.md` and `glossary.md`
  changes were written afterwards, from the run files and their `*_truncation.json`. The runs (test split, same
  custom no-chunking mode as the e5-base runs): R2 / A2 / B1 for **bge-m3** (suffix `-m3`, 8,192 tokens,
  no prefixes) and **multilingual-e5-large** (suffix `-e5L`, 512 tokens, `query: `/`passage: `). Added
  `evaluate_gap.py --report main` → `results/dense_main_models.md` (same metrics, subsets, paired tests and
  truncation table; e5-base and BM25 rows included for comparison; 14 comparisons × 3 subsets).
  Result (nDCG@10, change from English, family 323 / all 836): the round trip (A) costs bge-m3 nothing
  (−0.2% / +2.4%, not significant) and *helps* e5-large (+6.9% p≈0.03 / +5.7% p≈0.01). Gujarati directly (B):
  bge-m3 **−12.1% (p≈0.014) / −10.5% (p≈0.002)**; e5-large −3.9% (p≈0.41, not significant) / **−13.6% (p<0.0001)**.
  **bge-m3 reads all 836 Gujarati queries in full (0 over the limit) and still loses ~10–12%**, so truncation is
  not the whole reason for the Gujarati gap (e5-base B1 had 124 queries cut). On Gujarati e5-base is the weakest
  of the three; bge-m3 and e5-large do not clearly beat each other (e5-large ahead on family p≈0.02, bge-m3 ahead
  on all p≈0.055). On English the three models are not significantly different (all p>0.16).
  Checked: all six run files have 836 queries × 100 lines; the e5-base rows in the new report equal
  `dense_runs.md` (R2 0.2198, A2 0.2195, B1 0.1873 on family); `--report dense` and the default BM25 report still
  reproduce `results/dense_runs.md` and `language_gap_bm25.md` byte for byte (git shows no change); the R1u sanity
  check passes. **Not checked:** I did not re-run anything on Colab; the settings (model, limit, prefixes) are read
  from the truncation files and the notebook. Caveats: Gujarati queries are machine-translated English; no
  chunking (unlike the 2026-10-14 runs); 42 paired tests with no multiple-comparison correction, so single p-values
  near 0.03 (including e5-large's gain from the round trip) are weak evidence; R@100 not in this report.

- **Gujarati queries vs Gujarati statutes (strategy E): notebook prepared, not run** (needs Colab).
  `notebooks/dense_colab_gu_statutes.ipynb` runs `scripts/dense.py` custom mode with
  `--queries queries_test_gu.tsv --corpus statute_texts_gu.jsonl` for bge-m3, e5-large and e5-base (run files
  `dense_{bgem3,e5large,e5base}_gu_gustat_test.txt`), built from `dense_colab_main_model.ipynb`. No change to
  `dense.py`. Statute vectors go to `cache_gu/`, **not** `cache/`: `dense.py` keeps one statute cache per model,
  so a different corpus in the same folder would overwrite the English statute vectors (found by reading the
  cache code; the key includes a hash of the corpus, so results would still be right, only slower).
  Checked: the code cells compile and the notebook is valid JSON; not run, so no numbers yet.
  Expect heavy truncation: Gujarati takes more tokens, so e5 (512) will cut most Gujarati statutes; bge-m3 (8,192) is the
  fairer test. Queries and statutes were translated by the same model (IndicTrans2 1B), so a gain over B1 may partly
  come from matching translation style. Not done yet: add E to `evaluate_gap.py` and write the results once the
  runs exist; BM25 for E and R0.
- **`dense.py --trust-remote-code` added (custom mode, off by default)** so `Alibaba-NLP/gte-multilingual-base`
  (8,192 tokens, 305M, needs the model repo's own code) can be run. Checked: the script compiles and `--help` shows the
  flag. It then ran on Colab (the run files exist, so gte loaded with the pinned `transformers<5`): `dense_gte_gu_gustat`
  (E) and `dense_gte_gu` (Gujarati vs English statutes, a check that gte handles Gujarati at all; compared with
  bge-m3's B1-m3 family nDCG@10 0.176). The model card does not name Gujarati among its "70+" languages; the check passed
  (see the first entry of this date).

## 2026-11-10
- **Family ID lists for train and dev.** `scripts/build_ids.py` now writes `family_{train,dev,test}_ids.txt`
  with the same `is_family()` rule as before (it only wrote the test list). Needed to translate only the
  family train queries for fine-tuning (`translate.py --ids`). Result: 2,384 train / 278 dev / 323 test,
  matching the counts in CLAUDE.md. Checked: re-ran the script with ir-measures 0.4.3 installed in the
  project `.venv` (it was missing); every other output file is byte-identical (git shows no change),
  `family_test_ids.txt` included, and the dummy-run scores are unchanged.
- **Statutes translated to Gujarati and checked; 2 section numbers corrected.** The translation
  (committed 2026-11-04 as `ac5ea85`) ran on Colab with `notebooks/statuteTranslation.ipynb`:
  `translate.py` with `indictrans2-en-indic-1B`, beams=5, `--id-field statute_id --text-field text
  --items-per-chunk 4` → `data/processed/statute_texts_gu.jsonl`. The run hit a CUDA out-of-memory
  error (long legal sentences, 16 per batch); the last 63 statutes were translated after a restart with
  `--batch-size 4` (1 stuck sentence retried). Checked: 567 records, all statute IDs, no duplicates,
  no stuck, empty or mostly-English texts; Gujarati/English word ratio median 0.85; the longest texts
  are complete (S204 28,903 → 24,247 words, S194 10,294 → 8,539). Found: the letter of lettered
  sections is translated (`498A.` → `498એ.`, 34 statutes), the same way as in the Gujarati queries;
  line breaks between subsections are lost; and **2 headings have the wrong section number**:
  S261 (IPC 306, abetment of suicide, gold for 6 test queries) `303 છે.` and S386 (Succession Act 213)
  `212.` (Succession Act 212 is S385, so two statutes carried the same number). Added
  `scripts/fix_statute_numbers.py`, which copies the leading number's digits from the English text
  when they differ (the letter and the rest of the text are untouched). Checked: it changed exactly
  S261 → `306.` and S386 → `213.` (git diff: 2 lines), a second run changes nothing, and every
  statute's Gujarati text starts with a number. Not done: reading the Gujarati of the most-cited
  family sections by eye.
## 2026-11-04
- **Dense language-gap runs logged** (written late, from the run files and `results/dense_runs.md`; I did not
  re-run anything, so the numbers are copied from that report). The runs were made on Colab with
  `notebooks/dense_colab.ipynb`, which calls the new custom mode of `scripts/dense.py` (any model, any query file,
  **no chunking**, truncation counted and saved as `runs/<run>_truncation.json`). `scripts/evaluate_gap.py` got
  `--report dense` → `results/dense_runs.md` (the default BM25 report is unchanged). Six new runs, test split,
  `multilingual-e5-base` and `l3cube-pune/indic-sentence-similarity-sbert` (called "Indic SBERT" below):
  R2 / R2-indic (English), A2 / A2-200M (En→Gu→En, 1B / 200M), B1 / B1-indic (Gujarati queries directly).
  Result (nDCG@10, e5-base, family 323): English 0.2198; A2 0.2195 (p≈0.95), A2-200M 0.2149 (p≈0.43), so the
  round trip costs nothing for dense; **B1 0.1873 = −14.8% (p≈0.0004)**. On all 836: B1 −25.2% (p<1e-5). Without
  leaky queries (family_clean 282): B1 −14.6%. Dense beats BM25 in every matched pair (e.g. R1s → R2 +23% on
  family, p≈0.005). Indic SBERT is far below e5-base (family nDCG@10 0.099 on English), and its Gujarati gap is
  −11% on family (p≈0.04) but not significant on all. Truncation (512 tokens): e5-base cuts 78 English queries but
  124 Gujarati ones (Gujarati uses more tokens), so part of B1's gap may be truncation, not language. Not tested.
  Caveats: Gujarati queries are machine-translated from English; no chunking, so unlike the 2026-10-14 runs
  (bge-m3, e5-large, bge-large-en) long statutes are cut at 512 tokens (153 of 567 for e5-base); R@100 is not in the
  report; 33 paired comparisons (11 on each of 3 subsets) with no multiple-comparison correction. Docs: added the results section, the dense
  commands in `how_to_run.md` and two decisions. Not done: bge-m3 / e5-large on Gujarati queries, strategy C,
  chunking for the Gujarati runs.
- **Embedding vectors kept out of git** (`.gitignore`, see decisions.md 2026-10-30; the `.gitignore` change
  was not logged at the time).

## 2026-10-31
- **Glossary: language-gap section added** (`glossary.md`): language gap, strategies A/B/C, the run codes
  (R1u, R1, R1s, A1, A1-200M, R2, A2, A2-200M, B1, R2-indic, B1-indic) with what each run is, and the
  statistics terms (paired comparison, null hypothesis, p-value, randomisation test, t-test, Holm). Reason: the
  codes were used in reports without a key. Docs only; the dense results themselves are not yet logged here.

## 2026-10-30
- **First language-gap numbers for BM25** (English vs English → Gujarati → English). Added
  `scripts/text_norm.py` (the `fix_spacing` rule, identical to `translate.py`; changes 198 of 836 masked
  test queries), options `--queries`, `--run-name` and `--fix-spacing` in `scripts/bm25_en.py` (a custom
  `--run-name` writes only `runs/<name>_test.txt` and skips the v1/v2 table; with no options the code path is
  unchanged, but I did not re-run it), and `scripts/evaluate_gap.py` → `results/language_gap_bm25.md`
  (R@5/10/20, nDCG@10, MAP, MRR@10 on all / family / all_clean / family_clean, plus paired t-test and
  sign-flip randomisation test on per-query nDCG@10). New runs: `bm25_en_masked`, `bm25_en_masked_spacefix`,
  `bm25_gu2en_1B` (A1), `bm25_gu2en_200M` (A2); R1u is the existing `bm25_en_v2_test.txt`.
  Result: masking and the spacing fix have no effect (nDCG@10 0.1289 in all three English runs).
  Round-trip gap on family (323): nDCG@10 −7.7% with 1B (p≈0.017) and −12.1% with 200M (p≈0.0005); without
  leaky queries (282) −7.8% and −12.6%; on all 836 about −4.5% / −4.4% (p≈0.07 / 0.15, not significant). 1B beats 200M
  on family (p≈0.02), equal on all.
  Checked: R1u reproduces `results/bm25_en_test.tsv` (nDCG@10, R@10, MAP on all 4 subsets); every run has all
  836 query IDs; the t-test and randomisation p-values agree. The spacing-fix run failed once on the Pyserini
  network timeout and was simply re-run. Caveats: the Gujarati queries are machine-translated from English, so
  this measures round-trip translation loss, not real Gujarati text; BM25's ceiling is low (about 0.13), so
  the absolute gap is small; about 15 tests were run with no multiple-comparison correction. Note: the
  translated query files are at `data/processed/queries_*_gu*.tsv` (not a `translations/` folder) and
  are tracked in git. Not done: `results.md` and `how_to_run.md` not yet updated for these runs.

## 2026-10-29
- **Docs brought up to date and checked against the files** (data.md, decisions.md,
  how_to_run.md, README.md, CLAUDE.md layout). Found: the masking script, masked queries,
  translation notebooks and `handtrans_sample.tsv` were not documented, `data.md` still said names
  were "not handled", and `how_to_run.md` still pointed at `../venv`. Added: a "Masked queries" section,
  the translate/mask/sample commands, and four decisions (masking, IndicTrans2 1B on Colab, back-translation
  models, errors left unfixed). Checked: all 11 `queries_*.tsv` have the right row counts
  (6,465 / 826 / 836), header, no duplicate or missing IDs, no empty rows; dev files are in ID
  order, the three test translation files are not; `sample_handtrans.py` re-runs to an identical file.
  Not run: `translate.py` (needs a GPU). Open: `requirements.txt` lacks the translation packages; the two
  untracked `requirements-freeze-py312*.txt` are not described anywhere.
- **Teammate's report added to the docs** (Nisarg's summary of his masking and translation work, which
  he hadn't documented). Checked against the repo: the committed `_masked.tsv` files are exactly the
  **regex-only** output of `mask_pii.py` (re-ran its rules on all three splits: 0 differences), so spaCy was
  **not** used, and my earlier same-day wording that it was is corrected. Name examples like "Deepika" and
  "Somnath" come from the "my name is X" rule. Also confirmed: test-0019/0048/0042/0255 errors, the
  `[ઇમેઇલ]`/`[ફોન]` placeholders, `data/raw/` and unmasked queries still tracked in git, real names still
  in `ilsic_exploration.md`. Not in the repo, so recorded as reported only: `statute_texts_gu.jsonl`,
  family dev/train translations, model revision hash, speed, the "spaCy flagged ~4,900 names" figure.
  Found: there is no `nisarg` branch locally or on origin (his work reached `main` through PRs #2 and #3),
  and the script's spaCy step is on by default, so it must be run with `--no-spacy`.
- **Gujarati → English test translation with the 200M model** (for A4, translator comparison), on
  Colab with `ai4bharat/indictrans2-indic-en-dist-200M` (beams=5) →
  `data/processed/queries_test_gu2en_200m.tsv`. 836 queries in 1,421 s on a T4 (8,629 sentences,
  2 stuck sentences retried). Checked: 836 rows, all IDs, no duplicates, no stuck or empty rows.
  Compared with the 1B back-translation on the same queries: word ratio median 1.01 (same), 78% of
  the original English word types come back (1B: 79%), section numbers kept 87/92 (same), dropped
  sentence starts in 4 queries (2 family: test-0110, 0210, 0692, 0781) vs 6 for 1B; 2 of them
  (0210, 0781) are dropped by both models. So by these rough checks the two are very close; A4's retrieval
  scores will decide. Found: 6 Gujarati words left untranslated in 5 queries (test-0233, 0493, 0513,
  0678, 0756), each glued to punctuation or English (`પ્રશ્ન-1.Can`, `#પ્રથમ`); harmless for retrieval.
  Not fixed (same reason as the 1B errors). Note: on Drive, the shared `IT550/output/` folder holds
  header-only (14-byte) `queries_{test,dev}_gu2en.tsv`; the full files are the ones in `data/processed/`.

## 2026-10-28
- **Gujarati → English back-translation of test and dev** (strategy A input), on Colab with
  `ai4bharat/indictrans2-indic-en-1B` (beams=5) → `data/processed/queries_test_gu2en.tsv`,
  `queries_dev_gu2en.tsv`. Checked: 836 / 826 rows, all IDs present, no duplicates, no stuck or
  empty rows, no Gujarati script left; word count vs original English median 1.01; 79% (test) /
  78% (dev) of the original English word types come back; section numbers kept 87/92 (test,
  3 of the 5 misses are glued like `173crpc`, real losses test-0519 s.68, test-0697 s.306) and 171/172 (dev).
  Found: the model sometimes drops the first part of a sentence (back-translation < 75% of the
  original length: 6 test, 3 of them family, and 12 dev; e.g. test-0781 loses the false-case/FIR
  part). Not tied to sentence length. **Left unfixed on purpose:** it is a real strategy-A error and
  belongs in the language gap. Minor: test-0368 has ~60 repeated `*`, dev-0532 ends with a Hindi word.
  The 200M translator run for A4 followed on 2026-10-29.
- **English → Gujarati translation of dev** (same model and settings as test) →
  `data/processed/queries_dev_gu.tsv`. Checked: 826 rows, all IDs, in ID order, no stuck, empty or
  mostly-English rows, word ratio median 1.00, dev-0271 (7,268 words) translated to the end.
  Found: dev-0764 is Hindi in Devanagari, so the output is invented text (2 test, 1 dev, 14 train
  queries contain Devanagari); dev-0707's `=====` line became `= = = …` (harmless); `[NAME]` is
  sometimes translated to `[નામ]` and sometimes kept, even within one query (dev-0434).

## 2026-10-27
- **Personal-detail masking and first English → Gujarati run** (logged late, on 2026-10-29, from
  commit f9da8fa and a check of the files). `scripts/mask_pii.py` writes `queries_{train,dev,test}_masked.tsv`
  (regex rules only; the spaCy step in the script was not used); `scripts/translate.py` translated
  the masked test queries to Gujarati with IndicTrans2 1B. Checked on 2026-10-29: queries changed
  183 train / 25 dev / 20 test; no email or 10-digit mobile left in any split. Found: names are only
  partly masked (missed e.g. Vaiyaapuri, Rohit Seth, Ramesh, `Mrs.B`), about half of the 709 name
  replacements are placeholders like `Mr. X`, and the titled-name pattern sometimes swallows the
  next sentence's first word. Not fixed; see data.md.
- **Stuck translations fixed** in `scripts/translate.py`, and test re-translated where needed.
  Problem: in the first English → Gujarati test run, 17 of 836 outputs got stuck (16 in a run of
  hundreds of dots that dropped the rest of the query, triggered by `....` in the English; test-0794
  repeated one word ~30 times). Fix: runs of dots in English input are collapsed to one full stop
  before translating, and any output sentence that is still stuck (10+ dots, or a 2+ character
  word 5+ times in a row) is translated once more with `no_repeat_ngram_size=3`; other sentences
  are unchanged. The 17 rows were deleted and re-translated on Colab; `queries_test_gu.tsv` moved
  from `results/` to `data/processed/`. Checked: 836 rows, all IDs, no stuck/empty rows, the 17
  rows now have word counts close to the English (e.g. test-0297 12 → 47 words vs 37 in English).
  Known weak spots for the hand-check: English typos are translated literally ("wuashing" →
  washing, test-0297), and Hindi written in Latin letters stays Hindi (test-0472).

## 2026-10-14
- **Rocchio PRF evaluated.** Dev embeddings came back from Colab (truncated dev queries: bge-m3 1, dev-0271 at 10,080
  tokens; e5 73; bge-large-en 64). Checked: dev IDs match `queries_dev.tsv`, the vectors reproduce Colab's dev run
  files to ≤1.2e-6, and the statute/test vectors still reproduce the test runs. (`info.json` has dev fields but no
  test fields, so Colab's earlier test-step write never reached Drive.) `rocchio.py` per model → settings chosen on
  dev, one test run each. Test, with a paired randomization test (done in a scratch snippet, not a project script):
  only e5 changes significantly (family nDCG@10 +0.030, R@100 −0.030). bge-m3 +0.004 and bge-large-en −0.003 are
  within chance. Numbers in results.md.
- **Rocchio PRF code ready, waiting for dev embeddings.** `dense.py` got `--splits` (test/dev, default test). Checked
  with the stand-in model: test outputs byte-identical to the previous version, dev files created, caches reused.
  New `scripts/rocchio.py` (see decisions.md). Checked: the no-feedback grid row equals the evaluation of the dense
  dev run file; a hand-computed q' (k=3, β=0.5, γ=0.25) matches the script to 1e-10 and gives the same top 100;
  on the real test embeddings, the no-feedback setting reproduces Colab's three dense runs except for swaps between
  statutes tied within 2e-7 (re-normalising the query moves the last bit). Test was not used for any choice.
- **Dense retrieval evaluated (all 3 models, English test queries).** All three ran on Colab in one go. Only the
  `emb/` folder came back at first (as a Drive zip, unpacked to `data/emb/`, now moved to `data/processed/emb/`), so
  the run files were first rebuilt locally from the embeddings with `dense.py`'s `top_k_per_query`. Then Colab's own
  run files arrived and **replaced them** (they are what `dense.py` wrote). Compared with the local rebuild: not
  byte-identical, because Colab's and the local CPU round the last bit differently. Scores differ by ≤2e-6, every
  reordering is between statutes tied to within 2e-6, and 2 e5 queries swap a statute tied at rank 100. All
  evaluation scores (8 subsets × 4 metrics) and 498A counts are identical. Colab output (T4): bge-m3 89 s (S204 = 5
  chunks, S194 = 2; longest query 1,588 tokens), bge-large-en 43 s (longest query 1,485 tokens). The e5 output wasn't kept. The `info.json` files came back without the
  query-step fields (query hash, truncated count, GPU, versions), probably because Drive hadn't synced the rewrite
  yet. The vectors themselves were checked: the statute hash matches the current `statute_texts.jsonl`, row order
  matches the statutes and queries, all vectors have length 1, no NaNs. Counts: bge-m3 chunked 2 statutes (S194, S204,
  572 chunks), e5 153 (1,111 chunks), bge-large-en 144 (1,050). Truncated queries: 0 / 79 / 62. Made
  `long_en_test_ids.txt` (union, 81). Results in results.md: all dense models beat BM25 (nDCG@10 0.170–0.193 vs
  0.129; R@100 0.58–0.62 vs 0.43). bge-large-en is best on nDCG@10 and bge-m3 on R@100. 498A in the top 10: 11–20 of 95
  (BM25 0). Checked: every number in the new results.md tables against `results/eval_*.tsv` (32 subset cells + 3 rows).
- **Dense retrieval scripts written, not yet run on a GPU.** `scripts/dense.py` (Colab: encode and write
  the run, cache embeddings in `data/processed/emb/<model>/`), `scripts/evaluate.py` (local: the 6 subsets,
  plus `long`/`short` with `--long`) and `scripts/statute_ranks.py` (rank of one statute, default IPC 498A = S258,
  across runs). Decided with the team: chunk only statutes longer than the model's limit (for bge-m3 that's
  S194 and S204, Income Tax s.2/s.10, longer than 8,192 tokens, so "no statute exceeds the limit" is false),
  and truncate queries over 512 tokens for the 512-token models, reporting them as a `long` subset (see
  decisions.md). Checked: `evaluate.py` on both BM25 runs reproduces all 12 rows of `results/bm25_en_test.tsv`
  exactly. `statute_ranks.py` gives BM25 498A top-100 counts of 16 (v1) and 21 (v2), as before. `dense.py`
  was run end to end with a stand-in model (whitespace tokenizer, bag-of-words vectors) on a copy of the data:
  chunks cover each long text with exactly 128 tokens of overlap and none exceeds the budget; best-chunk scores
  and ranks match a brute-force loop on 120 queries for 2 models; prefixes reach the encoder; a second run
  loads the cache; and `evaluate.py` reads the run files. Real token counts (chunked statutes, truncated
  queries) will come from the Colab run. While testing, `evaluate.py` overwrote `results/bm25_en_test.tsv`
  (same file name). It was restored from git, and the outputs are now named `results/eval_<run>.tsv`.
- **Git repository set up** for sharing on GitHub. Added `.gitignore` (excludes `__pycache__`, venvs,
  the rebuildable Lucene index `data/processed/bm25_en_index/`, and the scratch `temp.py`),
  `requirements.txt` (ir-measures 0.4.3, pyserini 2.4.0, the versions used so far), and a root
  `README.md`. `how_to_run.md` setup now creates a venv inside the project instead of using the
  shared `../venv`. All of `data/raw/` is committed unchanged (the 3 extracted `.jsonl` files match
  their `.xz` originals byte for byte). Found: `../venv` no longer works, because the OS now only has
  Python 3.14 and the venv was built on 3.12, so `import pyserini` fails.

## 2026-10-01
- **Lucene query-length limit checked.** Counted distinct analysed terms per query with Anserini's
  analyser: max 921 (train), 928 (dev-0271, the 7,308-word query), 387 (test). None reach the 1,024 limit,
  so raising it in `bm25_en.py` is only a safeguard and BM25 results are unaffected. Corrected the reason
  in decisions.md (it wrongly said some queries exceed the limit; that came from a synthetic smoke test)
  and the code comment. No re-run needed (only a comment changed).
- **Heading space fix + BM25 v2.** `build_ids.py` adds a space after the leading section number in
  `statute_texts.jsonl` (565 of 567 texts changed). `bm25_en.py` now writes `runs/bm25_en_v2_test.txt`
  and scores v1 (frozen file) and v2 in `results/bm25_en_test.tsv` (new `run` column). Result: top-10
  metrics unchanged (821/836 queries have the same top 10), and R@100 0.423 → 0.426 (leaky queries 0.395 → 0.421).
  IPC 498A (gold for 95 test queries) is never in BM25's top 10, and in the top 100 only 16 → 21 times.
  Checked: each text change is exactly one inserted space, other outputs unchanged, v2 run has
  all 836 queries, and the v1 run file is untouched. Problem: Pyserini's import needs
  `raw.githubusercontent.com`, which times out inside Claude Code's sandbox (including `!` commands).
  Run in a separate terminal it works, and a re-run there gave identical scores.

## 2026-09-30
- **Leaky queries flagged** (`scripts/flag_leaky.py` → `data/processed/leaky_test_ids.txt`):
  67 of 836 test queries (8.0%, 41 of them family) mention one of their own gold section numbers.
  Checked: read all 67 matches in context, no false positives. `bm25_en.py` now reports 6 subsets
  (all/family × all/clean/leaky). The run file is unchanged. Removing leaky queries changes BM25
  nDCG@10 by <0.005. Found: 24 lettered-section statute texts start like `498A.Husband`, which
  Lucene keeps as a single token (not fixed, open in decisions.md).
- **English BM25 baseline** (`scripts/bm25_en.py`, Pyserini 2.4.0 with default k1=0.9, b=0.4).
  Test scores: all nDCG@10 0.129 / R@10 0.189 / R@100 0.423 / MAP 0.099;
  family 0.178 / 0.247 / 0.506 / 0.130 (see [results.md](results.md)). Lucene's
  1,024-term query limit was raised because some queries are thousands of words long.
  Checked: 567 docs indexed, all 836 queries in the run (2 got fewer than 100 results),
  defaults confirmed equal to explicit k1=0.9/b=0.4, R@10 recomputed by hand matches,
  re-run gives identical files.
- **Docs folder created.** Added `docs/` (this log, background, data, decisions, glossary,
  results, how_to_run) and pointed CLAUDE.md at `docs/README.md`.
- **Control-character cleaning** (`scripts/build_ids.py`): in titles, statute texts and
  query texts, `\x97`→—, `\x96`→–, and other `\x80`–`\x9f` characters removed. Changed:
  7 titles, 14 statute texts, 0 queries. Only `statutes.tsv` and `statute_texts.jsonl`
  changed. Checked: no `\x80`–`\x9f` left in any `data/processed/` file, dummy scores
  unchanged, `data/raw` untouched.
- **Original exploration scripts restored** (`00_prepare.sh`, `01`–`03`, `common.py`,
  `results.json`). Two edits to `common.py`: `DATA` now defaults to `data/raw/ILSIC-dataset`
  (it pointed at another machine's path), and `load_jsonl` reads `.jsonl.xz` when there's no
  plain `.jsonl`. `build_ids.py` was switched to the original helper names. Checked:
  `build_ids.py` outputs byte-identical to before, `02_analysis.py` regenerates an identical
  `results.json`, and `03_extra_checks.py` output is unchanged. Known issue: `01_inventory.py`
  skips `.xz` files, so on `data/raw` it shows less than on an extracted copy.
- **`scripts/build_ids.py` created.** Makes statute IDs, query IDs, qrels, the family test
  list and a dummy run (see [data.md](data.md)). Checked: 567 statutes, 6,465/826/836
  queries, all labels map to an ID, qrels match the raw labels exactly, 323 family test
  queries, re-running gives identical files.
- **Dummy word-overlap run evaluated** to prove the qrels and run formats work (scores
  in [results.md](results.md)). Installed `ir-measures` 0.4.3 into `../venv`.

## Before 2026-09-30
- **ILSIC dataset explored** (findings in `../ilsic_exploration.md`): chose ILSIC-Lay,
  defined the family subset, and listed the data problems.
