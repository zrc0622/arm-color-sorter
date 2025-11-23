# arm color sorter

## 数据收集
```
F:\isaac-sim\python.bat collect_demonstrations.py --task simple --save_dir data/simple
F:\isaac-sim\python.bat collect_demonstrations.py --task medium --save_dir data/medium --num_episodes 100
```

## 模型训练
```
python train_bc.py --model mlp --data_dir data/simple --model_save_path models/simple/mlp_policy.pth
python train_bc.py --model mlp --data_dir data/medium --model_save_path models/medium/mlp_policy.pth
python train_bc.py --model attn --data_dir data/simple --model_save_path models/simple/attn_policy.pth
python train_bc.py --model attn --data_dir data/medium --model_save_path models/medium/attn_policy.pth
```

## 模型推理
```
F:\isaac-sim\python.bat eval_bc.py --model mlp --task simple --model_path models/simple/mlp_policy_250.pth  --num_episodes 10
F:\isaac-sim\python.bat eval_bc.py --model mlp --task simple --model_path models/medium/mlp_policy_250.pth  --num_episodes 10
F:\isaac-sim\python.bat eval_bc.py --model mlp --task medium --model_path models/medium/mlp_policy_250.pth  --num_episodes 100
F:\isaac-sim\python.bat eval_bc.py --model mlp --task medium --model_path models/medium/mlp_policy_125.pth  --num_episodes 100

F:\isaac-sim\python.bat eval_bc.py --model attn --task simple --model_path models/simple/attn_policy_350_50.pth  --num_episodes 10
F:\isaac-sim\python.bat eval_bc.py --model attn --task medium --model_path models/simple/attn_policy_350_50.pth  --num_episodes 100
F:\isaac-sim\python.bat eval_bc.py --model attn --task medium --model_path models/medium/attn_policy_350_50.pth  --num_episodes 100
F:\isaac-sim\python.bat eval_bc.py --model attn --task medium --model_path models/medium/attn_policy_175_50.pth  --num_episodes 100
```

## 实验结果
mlp s s (250): 0% 夹起一个后在空中卡死，无法放下
mlp m s (250): 0% 夹空后在空中卡死
mlp m m (250): 0%

mlp m s (125)：0% 根本夹不了，在空中卡死

上下文长度50
attn s s (350): 100%
attn s m (350): 0% 无法夹起，只会从固定位置夹，没夹到就反复夹

attn m s (350): 100%
attn m m (350): 80%

attn m m (175): 4%

上下文长度20，成功一个
上下文长度25，成功两个