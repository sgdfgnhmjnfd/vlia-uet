2026-12-04 20:16:03 machine free (uptime: load average: 10.64, 40.81, 65.78)
2026-12-04 20:50:59 PAUSED by Trang during C extract (139 feature files kept); resume: setsid nohup bash scripts/run_cfg_official.sh
2026-12-04 21:25:31 RESUMED by Trang (GPU free, support ended 20:55)
2026-12-04 21:27:19 machine free (uptime: load average: 1.51, 3.11, 7.13)
2026-12-05 12:45:14 RESUMED after machine restart (extract stopped 2026-12-04 21:28; 142 feature files kept)
2026-12-05 12:45:14 machine free (uptime: load average: 2.09, 0.80, 0.30)
2026-12-05 13:52:08 GATE C PASS: {"units":299,"match_old":299,"correct":298,"token_equal_old":299,"mismatch_units":[],"tokens_sha256":"2c22e4254980e93921988ec271a46ca818f3bd52abddf0e21eaf8d4a560a8855"}
Gate F: units 299, equal {'tokens': 299, 'ask': 299, 'correct': 299}, tau new 0.010561074356263286 old 0.010561074356263286, F correct 209, asks 51
2026-12-05 14:44:51 GATE F PASS
2026-12-05 14:44:51 rollout E2E-sup-p25-CL (0 done)
2026-12-05 14:45:25 FAILED rollout E2E-sup-p25-CL
2026-12-05 14:46:29 BLOCKED: EGL cannot init (NVIDIA userspace 595.112 vs kernel module 595.99 after auto-upgrade 13:31); 0 episodes written; waiting for Trang
2026-12-05 15:48:35 RESUMED after reboot by Trang (driver 595.112.07 loaded); C_DONE and F_DONE kept
2026-12-05 15:48:35 machine free (uptime: load average: 0.89, 0.51, 0.23)
2026-12-05 15:48:35 rollout E2E-sup-p25-CL (0 done)
2026-12-05 16:32:32 done E2E-sup-p25-CL: 299 episode files
2026-12-05 16:32:32 rollout E2E (0 done)
2026-12-05 17:17:32 done E2E: 299 episode files
2026-12-05 17:17:32 STOP B reached (C and F rolled out); G not started
2026-12-05 17:38:05 G CHECK PASS: G check: 20/20 byte-equal
2026-12-05 17:38:05 rollout E2E-gen-p25 (0 done)
2026-12-05 18:28:21 done E2E-gen-p25: 299 episode files
