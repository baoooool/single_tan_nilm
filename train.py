"""For the train program, all electrical appliances corresponding to REFIT have a python file of train and test"""
import os
import sys
from data.train_loader import DataGenerator, save_checkpoint
import torch
from tqdm import tqdm
import datetime

# === 新增 TensorBoard 导入 ===
from torch.utils.tensorboard import SummaryWriter

# 导入自定义的模型架构 TAN_Plus，以及损失函数计算方法
from nnet.tans import TAN_Plus, compute_loss, compute_loss_val, compute_ce_loss  # 训练用MSE，测试用MAE（刚好找最好）

# ==========================================
# 1. 环境与路径配置
# ==========================================
# 指定使用的 GPU 编号为 0
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

# 获取当前脚本所在绝对路径，并将项目根目录加入系统路径，以便导入其他模块
current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.abspath(os.path.join(current_dir, '../'))
sys.path.append(root_dir)

# 数据集所在路径配置
direction = './data/REFIT_dataset/refit_64dis_sam8_sen0'  # todo: 此处需确保路径正确

# ==========================================
# 2. 超参数与数据集设定
# ==========================================
data_set_name = 'REFIT'
app_name = 'dishwasher'  # 当前训练的目标电器：洗碗机

# 根据不同的数据集设置对应的 batch_size 和涵盖的电器列表
if data_set_name == 'REDD':
    batch_si = 32
    all_ap = ['dishwasher', 'microwave', 'fridge']
else:
    # REFIT 数据集配置
    batch_si = 64
    all_ap = ['washingmachine', 'dishwasher', 'microwave', 'fridge', 'kettle']

# 检查点（模型权重）保存的目录路径
check_path = 'check_' + app_name + '/'
val_losses = {}
all_losses = []

# ==========================================
# 3. 模型初始化
# ==========================================
# 实例化 TAN_Plus 模型并将其移动到 GPU 上
model = TAN_Plus(
    L1=3,             # 编码器相关维度/层数参数
    N=32,             # 特征维度大小
    B=3,              # 瓶颈层数量或通道参数
    O=32,             # 输出维度
    P=96,             # 卷积网络中的通道放大参数
    Q=3,              # 某种模块的堆叠数量或参数
    num_spks=5,       # 支持的电器（speaker类比）数量，REFIT为5种
    spk_embed_dim=32, # 电器特征嵌入(embedding)的维度
    Head=4,           # 多头注意力机制的头数
    causal=False      # 是否使用因果卷积（False表示可以看未来的信息，常用于Seq2Point非实时系统）
).cuda()

# 遍历模型参数，计算并打印可训练参数的总量
numparams = 0
for f in model.parameters():
    if f.requires_grad:
        numparams += f.numel()
print('Trainable Parameters: {}'.format(numparams))

# ==========================================
# 4. 数据加载器初始化
# ==========================================
# 初始化自定义的数据生成器
dataset = DataGenerator(direction,
                        batch_size=batch_si,
                        app=all_ap,
                        threshold=False,
                        norm=False)

# 获取训练集、测试集和验证集的批次数量 (batch number)
batch_num = dataset.tr_num
batch_num_te = dataset.te_num
batch_num_val = dataset.va_num

# ==========================================
# 5. 核心训练流程定义
# ==========================================
def run(check='check_' + app_name + '/spexlast.pt', lr=1e-4, e_num=100):
    """
    训练主函数
    :param check: 断点续训的模型文件路径
    :param lr: 学习率 (learning rate)
    :param e_num: 训练的轮数 (epochs)
    """
    # === 新增 TensorBoard 实例化 ===
    # 获取当前时间作为独立后缀，例如 "20260512-1815"
    current_time = datetime.datetime.now().strftime("%Y%m%d-%H%M")
    log_dir = f"runs/{app_name}_lr{lr}_{current_time}"
    writer = SummaryWriter(log_dir=log_dir)
    print(f"TensorBoard log directory: {log_dir}")
    
    best_val_loss = float('inf')  # 初始最佳验证集联合损失，设为无穷大
    clip_grad_norm = 5      # 梯度裁剪阈值（当前为0表示不裁剪）
    val_ce_weight = 0.5     # 验证集联合指标中 CE 的权重
    tr_step = 0
    
    # 用于记录各类损失的历史数据，方便后续画图或分析
    loss_tr_list, loss_val_list, loss_te_list = [], [], []
    ce_tr_list, ce_val_list, ce_te_list = [], [], []
    loss_val_sep = {}
    epoch = 0               # 当前的 epoch 计数
    no_improve_epochs = 0   # 验证集表现没有提升的 epoch 数（用于早停）
    patience = 30           # 早停容忍度（连续 30 个 epoch 没提升就停止训练）
    
    # 使用 Adam 优化器
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    
    # 新增：当验证集 MAE 连续 10 个 epoch 没有下降时，将学习率乘以 0.5
    # min_lr 防止学习率降得无限小
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode='min', factor=0.5, patience=10, min_lr=1e-6, verbose=True
    )

    # --- 辅助函数：安全解析历史损失记录 ---
    def _safe_get_two_losses(raw_losses):
        if isinstance(raw_losses, (list, tuple)):
            if len(raw_losses) >= 2:
                return raw_losses[0], raw_losses[1]
            if len(raw_losses) == 1:
                return raw_losses[0], []
        return [], []

    # --- 辅助函数：安全解析最佳验证损失 ---
    def _safe_best_val(raw_best):
        if isinstance(raw_best, (list, tuple)) and len(raw_best) > 0:
            raw_best = raw_best[0]
        if isinstance(raw_best, torch.Tensor):
            raw_best = raw_best.item()
        try:
            return float(raw_best)
        except (TypeError, ValueError):
            return float('inf')

    # --- 辅助函数：将张量/数字统一转为 float ---
    def _to_float(value):
        if isinstance(value, torch.Tensor):
            return float(value.item())
        return float(value)

    # --- 辅助函数：在原 checkpoint 基础上追加 scheduler 状态 ---
    def _save_checkpoint_with_scheduler(name, no_improve_epochs_now, epoch_now, batch_size_now,
                                        loss_list_now, ce_list_now, best_para_now):
        save_checkpoint(name, model, check_path, opt, no_improve_epochs_now, epoch_now, batch_size_now,
                        loss_list_now, ce_list_now, best_para_now)
        ckpt_path = os.path.join(check_path, name + '.pt')
        checkpoint_with_scheduler = torch.load(ckpt_path, weights_only=False)
        checkpoint_with_scheduler['scheduler_state_dict'] = scheduler.state_dict()
        torch.save(checkpoint_with_scheduler, ckpt_path)

    # --- 加载断点续训 (Checkpoint Loading) ---
    if check != 0 and os.path.exists(check): # 添加了对文件存在的安全检查
        # 如果提供了检查点路径，则加载模型参数、优化器状态和历史训练进度
        checkpoint = torch.load(check, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        epoch = checkpoint['epoch']
        no_improve_epochs = checkpoint.get('no_improve_epochs', 0)
        tr_step = epoch * batch_num # 恢复全局 step
        loss_tr_list, loss_val_list = _safe_get_two_losses(checkpoint.get('mae_loss_list', [[], []]))
        ce_tr_list, ce_val_list = _safe_get_two_losses(checkpoint.get('ce_loss_list', [[], []]))
        best_val_loss = _safe_best_val(checkpoint.get('best_para', [float('inf')]))
        if 'optim_state_dict' in checkpoint:
            opt.load_state_dict(checkpoint['optim_state_dict'])
        if 'scheduler_state_dict' in checkpoint:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

    # === 开始 Epoch 循环 ===
    for i in range(e_num):
        # 初始化当前 epoch 的损失累计器
        ce_val_sum, ce_te_sum, ce_tr_sum = 0, 0, 0
        maeloss_val_sum, maeloss_te_sum, mseloss_tr_sum = 0, 0, 0
        for key in dataset.app:
            loss_val_sep[key] = 0
            
        # 设置模型为训练模式 (启用 Dropout 和 BatchNorm 等)
        model.train()
        tr_iterator = dataset.gen_tr()
        
        # --- 训练阶段 ---
        for _ in tqdm(range(batch_num), desc='Training'):
            opt.zero_grad()  # 清空历史梯度
            data = next(tr_iterator, None)  # 优先使用已有迭代器
            if data is None:
                tr_iterator = dataset.gen_tr()
                data = next(tr_iterator)
            
            # 分支一：如果数据只包含分类相关的辅助特征（长度不为5）
            if len(data) != 5:
                aux = torch.tensor(data[0], dtype=torch.float32).cuda()
                aux_len = torch.tensor(data[1]).cuda()
                class_label = torch.tensor(data[2]).long().cuda()
                
                # 仅预测电器状态/分类
                pred_out = model.predce(aux, aux_len)
                # 计算交叉熵损失 (Cross Entropy Loss)
                ce_loss_tr = compute_ce_loss(pred_out, class_label)
                mae_loss_tr = torch.tensor(0.0).cuda() # 为了保持一致性
                mseloss_tr_sum += 0
                ce_tr_sum += ce_loss_tr
                # 这里给予分类损失较大的权重(5倍)
                loss_tr = 1 * ce_loss_tr
                
            # 分支二：包含完整的混合信号和目标纯净信号（用于重构）
            else:
                mix_wavs = torch.tensor(data[0].astype(float), dtype=torch.float32).cuda() # 总功耗(混合信号)
                clean_wavs = torch.tensor(data[1].astype(float), dtype=torch.float32).cuda() # 目标电器的真实功耗(纯净信号)
                aux = torch.tensor(data[2], dtype=torch.float32).cuda() # 辅助特征
                aux_len = torch.tensor(data[3]).cuda()
                class_label = torch.tensor(data[4]).long().cuda()
                
                # 模型前向传播，尝试从混合信号中分离出目标电器的信号
                rec_app_wav = model(mix_wavs, aux, aux_len)
                # 联合计算信号重构损失(mae/mse)和状态分类损失(ce)
                mae_loss_tr, ce_loss_tr = compute_loss(rec_app_wav, clean_wavs, class_label)
                
                mseloss_tr_sum += mae_loss_tr
                ce_tr_sum += ce_loss_tr
                # 联合损失 = 重构损失 + 5倍分类损失
                loss_tr = mae_loss_tr + 1 * ce_loss_tr
                
            # 反向传播，计算梯度
            loss_tr.backward()

            # 梯度裁剪 (防止梯度爆炸)
            if clip_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad_norm)
                
            # 更新模型参数
            opt.step()
            tr_step += 1
            
            # === 新增 TensorBoard 记录实时训练 Step 损失 ===
            writer.add_scalar('Train_Step/Total_Loss', loss_tr.item(), tr_step)
            writer.add_scalar('Train_Step/Reconstruction_Loss', mae_loss_tr.item(), tr_step)
            writer.add_scalar('Train_Step/CE_Loss', ce_loss_tr.item(), tr_step)

        # --- 验证阶段 ---
        model.eval() # 设置模型为评估模式 (关闭 Dropout 等)
        val_iterator = dataset.gen_val()
        with torch.no_grad(): # 关闭梯度追踪，节省内存并加速
            for _ in tqdm(range(batch_num_val), desc='Validation{}'):
                val = next(val_iterator, None)  # 优先使用已有迭代器
                if val is None:
                    val_iterator = dataset.gen_val()
                    val = next(val_iterator)
                
                # 验证集的逻辑与训练集相似，区别在于不更新参数，且计算的是 MAE (平均绝对误差)
                if len(val) != 5:
                    aux = torch.tensor(val[0], dtype=torch.float32).cuda()
                    aux_len = torch.tensor(val[1]).cuda()
                    one_hot = torch.tensor(val[2]).long().cuda()
                    pred_out = model.predce(aux, aux_len)
                    ce_loss_val = compute_ce_loss(pred_out, one_hot)
                    maeloss_val_sum += 0
                    ce_val_sum += ce_loss_val
                else:
                    mix_wavs = torch.tensor(val[0].astype(float), dtype=torch.float32).cuda()
                    clean_wavs = torch.tensor(val[1].astype(float), dtype=torch.float32).cuda()
                    aux = torch.tensor(val[2], dtype=torch.float32).cuda()
                    aux_len = torch.tensor(val[3]).cuda()
                    one_hot = torch.tensor(val[4]).long().cuda()
                    rec_app_wav = model(mix_wavs, aux, aux_len)
                    
                    # 使用专门的验证损失计算函数 (通常重构指标用 MAE)
                    l1_loss_val, ce_loss_val = compute_loss_val(rec_app_wav, clean_wavs, one_hot)
                    maeloss_val_sum += l1_loss_val
                    ce_val_sum += ce_loss_val

        # --- 记录指标 ---
        # 计算当前 epoch 的平均损失并记录到列表中
        current_tr_mse = _to_float(mseloss_tr_sum / batch_num)
        current_val_mae = _to_float(maeloss_val_sum / batch_num_val)
        current_tr_ce = _to_float(ce_tr_sum / batch_num)
        current_val_ce = _to_float(ce_val_sum / batch_num_val)
        current_val_combined = current_val_mae + val_ce_weight * current_val_ce
        
        loss_tr_list.append(current_tr_mse)
        loss_val_list.append(current_val_mae)
        ce_tr_list.append(current_tr_ce)
        ce_val_list.append(current_val_ce)
        
        # === 新增 TensorBoard 记录 Epoch 级别平均损失与参数直方图 ===
        writer.add_scalar('Epoch/Train_MSE_Loss', current_tr_mse, epoch)
        writer.add_scalar('Epoch/Val_MAE_Loss', current_val_mae, epoch)
        writer.add_scalar('Epoch/Train_CE_Loss', current_tr_ce, epoch)
        writer.add_scalar('Epoch/Val_CE_Loss', current_val_ce, epoch)
        writer.add_scalar('Epoch/Val_Combined_Loss', current_val_combined, epoch)
        writer.add_scalar('Learning_Rate', opt.param_groups[0]['lr'], epoch)
        
        # 记录模型权重和梯度的直方图 (可用于排查梯度消失/爆炸)
        for name, param in model.named_parameters():
            if param.requires_grad:
                writer.add_histogram(f'Weights/{name}', param.clone().cpu().data.numpy(), epoch)
                if param.grad is not None:
                    writer.add_histogram(f'Gradients/{name}', param.grad.clone().cpu().data.numpy(), epoch)

        epoch += 1

        # 新增：让调度器根据当前的验证集 Loss 决定是否降低学习率
        scheduler.step(current_val_combined)

        # --- 模型保存与早停 (Early Stopping) 机制 ---
        # 如果当前的平均验证集联合损失创下了历史新低
        if current_val_combined <= best_val_loss:
            best_val_loss = current_val_combined
            # 保存当前最佳模型为 'spexval'
            _save_checkpoint_with_scheduler('spexval', no_improve_epochs, epoch, batch_si,
                                            [loss_tr_list, loss_val_list], [ce_tr_list, ce_val_list],
                                            [best_val_loss])
            print(
                f"\033[1;33m [Save Best] Combined: {best_val_loss:.6f} "
                f"(MAE: {current_val_mae:.6f}, CE: {current_val_ce:.6f})\033[0m"
            )
            no_improve_epochs = 0 # 容忍度重置为 0
        else:
            no_improve_epochs += 1
            print(f'Continue for {no_improve_epochs} epochs. ')
            
        # 如果连续 patience (30) 个 epoch 都没有提升，提前终止训练
        if no_improve_epochs >= patience:
            print(f'Validation performance didn\'t improve for {patience} epochs. Stopping training.')
            break

        # 打印当前 epoch 的各项损失情况
        print('epoch:%d, va_mae_loss:%f, va_ce_loss:%f, va_combined_loss:%f' %
              (epoch, current_val_mae, current_val_ce, current_val_combined))

        # 保存带 epoch 标号的 checkpoint（保留历史节点）
        _save_checkpoint_with_scheduler('spexlast' + str(epoch), no_improve_epochs, epoch, batch_si,
                                        [loss_tr_list, loss_val_list],
                                        [ce_tr_list, ce_val_list],
                                        [best_val_loss])
        # 覆盖保存最新的 checkpoint（用于意外中断恢复）
        _save_checkpoint_with_scheduler('spexlast', no_improve_epochs, epoch, batch_si,
                                        [loss_tr_list, loss_val_list],
                                        [ce_tr_list, ce_val_list],
                                        [best_val_loss])

    # === 新增 TensorBoard 关闭 Writer ===
    writer.close()


# ==========================================
# 6. 主执行逻辑
# ==========================================
if __name__ == '__main__':
    # # 采用阶梯式/手动的学习率衰减策略进行训练微调
    
    # # 1. 首先加载第 96 个 epoch 的检查点，学习率为 1e-4，继续训练 50 轮
    # #run('check_' + app_name + '/spexlast96.pt', lr=1e-4, e_num=50)

    # # 1. 初始学习率设置为2e-4
    # run(check=0, lr=2e-4, e_num=50) # 加入 check=0 防止默认读取旧权重
    # # 2. 如果上一步由于早停或跑满50轮退出，再次以 1e-4 的学习率跑 50 轮（默认会读取最新的 spexlast.pt）
    # run(lr=1e-4, e_num=50)
    
    # # 3. 随后三次，将学习率降低至 5e-5，进行更加精细的模型微调，进一步榨取模型性能
    # run(lr=5e-5)
    # run(lr=5e-5)
    # run(lr=5e-5)
    run(check=0, lr=1e-4, e_num=150)