| condition | iterations | scenario | design | runs | worst outcome | settling [s] | SS pos. RMS [mm] | SS att. RMS [arcsec] | lateral speed [mm/s] | peak |h|/h_max | overshoot [%] |
|---|---|---|---|---|---|---|---|---|---|---|---|
| c0000 | 1 | nominal | MPC (ensemble) | 1 | unbounded | – | 131 | 90.3 | 2.92 | 0.168 | 0 |
| c0000 | 1 | nominal | MPC (nominal) | 1 | unbounded | – | 181 | 33.3 | 1.05 | 0.169 | 0 |
| c0001 | 1 | noise | MPC (ensemble) | 1 | unbounded | – | 277 | 94.1 | 2.84 | 0.168 | 0 |
| c0001 | 1 | noise | MPC (nominal) | 1 | unbounded | – | 535 | 59.3 | 1.11 | 0.167 | 0 |
| c0002 | 2 | nominal | MPC (ensemble) | 1 | bounded | – | 86.2 | 6.25 | 2.93 | 0.168 | 0 |
| c0002 | 2 | nominal | MPC (nominal) | 1 | unbounded | – | 592 | 18.1 | 1.46 | 0.168 | 0 |
| c0003 | 2 | noise | MPC (ensemble) | 1 | unbounded | – | 101 | 29.1 | 2.84 | 0.168 | 0 |
| c0003 | 2 | noise | MPC (nominal) | 1 | unbounded | – | 314 | 42.3 | 1.57 | 0.167 | 0 |
| c0004 | 5 | nominal | MPC (ensemble) | 1 | bounded | – | 26.5 | 6.2 | 3.07 | 0.168 | 0 |
| c0004 | 5 | nominal | MPC (nominal) | 1 | bounded | – | 58.1 | 20.3 | 1.57 | 0.168 | 0 |
| c0005 | 5 | noise | MPC (ensemble) | 1 | bounded | – | 40.3 | 26.5 | 3.08 | 0.168 | 0 |
| c0005 | 5 | noise | MPC (nominal) | 1 | bounded | – | 77.5 | 35.7 | 1.81 | 0.167 | 0 |
| c0006 | 10 | nominal | MPC (ensemble) | 1 | settled | 211 | 16.9 | 8.95 | 3.12 | 0.168 | 0 |
| c0006 | 10 | nominal | MPC (nominal) | 1 | settled | 205 | 14.4 | 21.4 | 1.47 | 0.167 | 0 |
| c0007 | 10 | noise | MPC (ensemble) | 1 | settled | 381 | 19.9 | 28.9 | 3.3 | 0.168 | 0 |
| c0007 | 10 | noise | MPC (nominal) | 1 | bounded | – | 11.8 | 47.3 | 1.73 | 0.166 | 0 |
| c0008 | 20 | nominal | MPC (ensemble) | 1 | settled | 192 | 11.6 | 12.1 | 3.11 | 0.167 | 0 |
| c0008 | 20 | nominal | MPC (nominal) | 1 | settled | 182 | 8.44 | 22.7 | 1.44 | 0.166 | 0 |
| c0009 | 20 | noise | MPC (ensemble) | 1 | settled | 175 | 10.6 | 28 | 3.32 | 0.167 | 0 |
| c0009 | 20 | noise | MPC (nominal) | 1 | bounded | – | 9.27 | 46.6 | 1.14 | 0.165 | 91.2 |
| c0010 | 50 | nominal | MPC (ensemble) | 1 | settled | 191 | 11.3 | 7.7 | 3.12 | 0.166 | 0 |
| c0010 | 50 | nominal | MPC (nominal) | 1 | settled | 172 | 6.15 | 17.4 | 1.41 | 0.165 | 0 |
| c0011 | 50 | noise | MPC (ensemble) | 1 | settled | 295 | 7.81 | 26.8 | 3.34 | 0.166 | 0 |
| c0011 | 50 | noise | MPC (nominal) | 1 | bounded | – | 3.02 | 70.3 | 0.982 | 0.166 | 112 |
