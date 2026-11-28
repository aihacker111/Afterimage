| Method | mAP (output) | AP50 (output) | mAP RF-DETR alone | Occ IoU t+1 | static t+1 | Occ IoU t+3 | static t+3 | System ms | Learn ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| raw | 28.5 | 36.2 | 28.5 | 13.7 | 13.7 | 4.7 | 4.7 | 2.4 | 0.0 |
| cv | 28.6 | 36.6 | 28.5 | 13.7 | 13.7 | 4.7 | 4.7 | 2.9 | 0.0 |
| frozen | 29.8 | 38.6 | 28.5 | 18.8 | 13.7 | 9.1 | 4.7 | 17.0 | 0.0 |
| fixed | 29.8 | 38.8 | 28.5 | 22.0 | 13.7 | 10.0 | 4.7 | 18.7 | 179.7 |
| ours | 29.7 | 38.6 | 28.5 | 21.1 | 13.7 | 10.2 | 4.7 | 18.6 | 230.8 |

Output mAP per window (domain = majority in window; `raw` = RF-DETR alone)

| Window | Domain | raw | cv | frozen | fixed | ours |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | clear | 78.9 | 79.5 | 78.7 | 79.9 | 79.9 |
| 1 | clear | 70.6 | 71.5 | 71.8 | 72.1 | 72.1 |
| 2 | dusk | 44.6 | 44.6 | 45.5 | 45.1 | 45.1 |
| 3 | dusk | 57.5 | 58.8 | 61.6 | 59.6 | 59.6 |
| 4 | night | 29.6 | 30.5 | 34.3 | 35.1 | 35.1 |
| 5 | night | 12.5 | 12.5 | 14.2 | 14.2 | 14.2 |
| 6 | night | 6.7 | 6.5 | 6.8 | 6.9 | 6.9 |
| 7 | fog | 18.7 | 18.4 | 19.5 | 18.6 | 18.6 |
| 8 | fog | 22.7 | 23.3 | 23.8 | 23.1 | 22.8 |
| 9 | fog | 21.7 | 21.6 | 22.3 | 22.1 | 22.3 |
| 10 | rain | 11.9 | 12.0 | 12.2 | 12.1 | 12.0 |
| 11 | rain | 10.1 | 9.5 | 11.2 | 11.5 | 11.3 |
| 12 | rain | 15.7 | 15.8 | 18.6 | 18.1 | 18.3 |
fixed: guard checks 25: pass 22, pause 2, recover 1

ours: evolution accepted 1, rejected 18, rolled back 0; final core: token_attn | lowrank_mlp | temporal_attn | dwconv | lowrank_mlp | proto_read
ours: guard checks 25: pass 22, pause 2, recover 1

