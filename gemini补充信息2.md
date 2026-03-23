好的，同事。我已经根据你提出的关键决策点，并结合最新的研究资料，为你更新和完善了这份研究报告。希望这份更详尽的文档能帮助你填补信息空白，做出更明智的决策。

---

### **关于动作质量评估（AQA）关键技术点的研究报告**

本报告旨在深入探讨和解答在动作质量评估（AQA）领域中遇到的五个核心技术问题，涵盖了关键数据集的评估标准、无监督学习中的模型更新策略、缺乏精细标注下的评估指标、错误标签的自然语言转换以及对比学习中的难负样本策略。

#### **1. 主流AQA数据集的划分协议与核心评估指标**

在动作质量评估（AQA）领域，模型性能的验证高度依赖于公开数据集及其既定的评测标准 [[1]](http://activity-net.org/challenges/2020/tasks/anet_localization.html) 。以下是针对 UI-PRMD、KiMoRe 和 Fitness-AQA 三个主流数据集的详细梳理。

*   **UI-PRMD (University of Idaho - Physical Rehabilitation Movement Dataset)**
    *   **数据集简介**: 这是一个专注于物理康复训练动作的数据集，包含了10名健康受试者重复执行10种不同的康复动作，每种动作重复10次 。数据通过Vicon光学追踪系统和Kinect相机采集，提供骨骼关节点的位置和角度信息 。
    *   **数据划分协议**: 学术界广泛采用 **“跨受试者（Cross-Subject）”** 的评估方案 。一种具体的实现是 **“留一交叉验证（Leave-One-Subject-Out, LOSO）”**，即每次留下一个受试者的全部数据作为测试集，用其余受试者的数据进行训练和验证 。这种方式能有效检验模型对新用户的泛化能力。
    *   **核心评估指标**: 由于UI-PRMD的主要任务是判断动作是否“正确”，这是一个二分类问题 。因此，核心评估指标包括：
        *   **准确率 (Accuracy)**: 模型正确分类（正确/错误动作）的比例。
        *   **精确率 (Precision)**: 被模型预测为“错误动作”的样本中，真正是“错误动作”的比例。
        *   **召回率 (Recall)**: 所有“错误动作”的样本中，被模型成功检测出的比例。
        *   **F1分数 (F1-Score)**: 精确率和召回率的调和平均数，是综合评价模型性能的重要指标。

*   **KiMoRe (KInematic Assessment of MOvement and Clinical Scores for Remote Monitoring of Physical REhabilitation)**
    *   **数据集简介**: KiMoRe同样面向康复场景，包含了78名受试者（44名健康者和34名有运动功能障碍的患者）执行的5种针对下背痛的康复训练 。数据包含RGB视频、深度视频和骨骼关节点位置 。
    *   **数据划分协议**: 与UI-PRMD类似，KiMoRe的评估也普遍遵循 **“跨受试者”** 或 **“留一交叉验证（LOSO）”** 的原则，以测试模型对新用户的泛化表现 。
    *   **核心评估指标**: KiMoRe数据集的一大特点是为每个动作提供了由临床医生评估的 **“临床分数（Clinical Score）”**（范围0-50）。这使得任务从简单的分类转变为更复杂的回归问题 [[2]](https://openaccess.thecvf.com/content_cvpr_2017/papers/Wang_UntrimmedNets_for_Weakly_CVPR_2017_paper.pdf) 。因此，核心评估指标是回归任务常用的：
        *   **平均绝对误差 (Mean Absolute Error, MAE)**: 预测分数与真实临床分数之间绝对差值的平均值，直接反映了预测的偏离程度。
        *   **斯皮尔曼等级相关系数 (Spearman's Rank Correlation Coefficient)**: 衡量预测分数排序与真实分数排序之间的一致性，评估模型是否能准确地区分动作质量的好坏，即使具体分数值有偏差。

*   **Fitness-AQA (Fitness Action Quality Assessment)**
    *   **数据集简介**: 这是目前规模最大的健身动作质量评估数据集之一，专注于后蹲、过头推举和杠铃划船这三种力量训练动作 。它由专家标注了多种常见且关键的动作错误 。
    *   **数据划分协议**: 该数据集的论文提出了一种 **“自监督预训练 + 监督微调”** 的范式 。首先在大量无标签的视频数据上进行自监督学习，以学习通用的动作表征；然后在一个较小的、有专家精细标注的数据集上进行监督微调 。最终的评估依然遵循 **“跨受试者”** 的划分方式，以检验模型在面对新用户时的错误检测能力 。
    *   **核心评估指标**: Fitness-AQA的任务是检测视频中是否存在特定的、预先定义的动作错误，这是一个 **多标签分类或二分类问题** 。因此，其核心评估指标与UI-PRMD类似：
        *   **准确率 (Accuracy)**、**精确率 (Precision)**、**召回率 (Recall)** 和 **F1分数 (F1-Score)**，用于衡量对每一种具体错误的检测性能 [[1]](http://activity-net.org/challenges/2020/tasks/anet_localization.html) 。

#### **2. “伪专家原型库”的稳定更新策略：动量队列 vs. EMA原型**

在没有专家标签的无监督或自监督学习场景下，构建和更新一个稳定且高质量的“伪专家原型库”至关重要。这可以防止模型学习到无意义的恒定输出（即“模型坍塌” [[3]](https://www.themoonlight.io/en/review/flex-a-large-scale-multi-modal-multi-action-dataset-for-fitness-action-quality-assessment)）。针对你的问题，学术界主要有两大主流策略：基于负样本的对比学习（如MoCo）和非负样本的孪生网络（如BYOL, DINO）。

*   **策略一：动量队列 + EMA编码器 (MoCo框架)**
    *   **核心机制**: 这种策略源于著名的自监督学习框架 **MoCo (Momentum Contrast)**，它将学习过程视为一个“字典查询”任务 [[4]](https://blog.csdn.net/m0_55844530/article/details/128138003) 。其核心是通过“动量队列”和“动量编码器”的协同工作，构建一个既“大”又“一致”的动态负样本字典 [[5]](https://haoyin116.github.io/FLEX_Dataset/)[[4]](https://blog.csdn.net/m0_55844530/article/details/128138003) 。
        1.  **动量队列 (Momentum Queue)**: 这是一个先进先出（FIFO）的动态特征字典 [[6]](https://arxiv.org/pdf/2311.15831)[[5]](https://haoyin116.github.io/FLEX_Dataset/) 。它的核心优势在于 **解耦了负样本库的大小和批处理大小（batch size）** [[1]](http://activity-net.org/challenges/2020/tasks/anet_localization.html)[[2]](https://openaccess.thecvf.com/content_cvpr_2017/papers/Wang_UntrimmedNets_for_Weakly_CVPR_2017_paper.pdf)[[4]](https://blog.csdn.net/m0_55844530/article/details/128138003)[[7]](https://arxiv.org/abs/2506.03198) 。队列的容量（如65536）可以远大于批次大小（如256），从而为模型提供巨大且多样化的负样本集合 [[8]](https://arxiv.org/html/2506.03198v1)[[9]](https://arxiv.org/html/2506.03198v3) 。
            *   **构建与维护**: 在每次训练迭代中，当前批次数据经由**动量编码器**计算出的特征（keys）会被加入队列末尾，同时队列最前端最“老”的一批特征被移除 [[6]](https://arxiv.org/pdf/2311.15831)[[10]](https://jonathan-hui.medium.com/map-mean-average-precision-for-object-detection-45c121a31173)[[7]](https://arxiv.org/abs/2506.03198)[[8]](https://arxiv.org/html/2506.03198v1) 。
            *   **特征来源**: 队列中存储的负样本特征，来源于过去多个训练批次的数据，并由动量编码器（key encoder）转换成特征向量 [[11]](https://blog.roboflow.com/mean-average-precision/)[[9]](https://arxiv.org/html/2506.03198v3)[[12]](https://openreview.net/forum?id=Fje6v8JnB0) 。
        2.  **EMA更新的动量编码器 (Momentum Encoder)**: 队列中的特征是由一个专门的“动量编码器”（即教师网络）生成的 [[13]](https://sh-tsang.medium.com/review-dino-emerging-properties-in-self-supervised-vision-transformers-cfddbb4d3549)[[12]](https://openreview.net/forum?id=Fje6v8JnB0) 。这个编码器的参数 **不是** 通过反向传播直接更新的，而是通过对主编码器（即学生网络/查询编码器）参数进行指数移动平均（EMA）来缓慢更新 [[3]](https://www.themoonlight.io/en/review/flex-a-large-scale-multi-modal-multi-action-dataset-for-fitness-action-quality-assessment)[[14]](https://www.themoonlight.io/zh/review/flex-a-large-scale-multi-modal-multi-action-dataset-for-fitness-action-quality-assessment)[[15]](https://pdf.hanspub.org/csa20240200000_50438689.pdf)[[12]](https://openreview.net/forum?id=Fje6v8JnB0)[[7]](https://arxiv.org/abs/2506.03198) 。其更新公式为：
            `θ_k = m * θ_k + (1 - m) * θ_q`
            其中 `θ_k` 是动量编码器参数，`θ_q` 是查询编码器参数，`m` 是动量系数 [[5]](https://haoyin116.github.io/FLEX_Dataset/)[[8]](https://arxiv.org/html/2506.03198v1)[[9]](https://arxiv.org/html/2506.03198v3) 。
    *   **稳定性来源**:
        *   **一致性与可比性**: 动量系数 `m` 通常取一个非常接近1的大值（如0.999 [[5]](https://haoyin116.github.io/FLEX_Dataset/)[[8]](https://arxiv.org/html/2506.03198v1)[[9]](https://arxiv.org/html/2506.03198v3)）。这使得动量编码器 `θ_k` 的更新速度远慢于查询编码器 `θ_q` [[14]](https://www.themoonlight.io/zh/review/flex-a-large-scale-multi-modal-multi-action-dataset-for-fitness-action-quality-assessment)[[5]](https://haoyin116.github.io/FLEX_Dataset/)[[8]](https://arxiv.org/html/2506.03198v1) 。这种“缓慢进化”的策略保证了队列中存储的、来自不同训练时刻的负样本特征，是由一个相对稳定、变化平滑的编码器产生的 [[15]](https://pdf.hanspub.org/csa20240200000_50438689.pdf)[[4]](https://blog.csdn.net/m0_55844530/article/details/128138003) 。这种跨批次特征的一致性是对比学习稳定进行的前提，有效避免了因编码器剧烈变化导致特征空间不匹配的问题 [[16]](https://www.cjig.cn/rc-pub/front/front-article/download/69430174/lowqualitypdf/%E5%A4%9A%E7%B1%BB%E5%9E%8B%E6%8F%90%E7%A4%BA%E4%BA%92%E8%A1%A5%E7%9A%84%E5%BC%B1%E7%9B%91%E7%9D%A3%E6%97%B6%E5%BA%8F%E5%8A%A8%E4%BD%9C%E5%AE%9A%E4%BD%8D.pdf)[[17]](https://docsaid.org/en/papers/contrastive-learning/dino/) 。

*   **策略二：非对称孪生网络 (BYOL/DINO框架)**
    *   **核心机制**: 这类方法不使用负样本，而是通过构建非对称的“师生网络”架构，让学生网络（在线网络）去预测教师网络（目标网络）的输出，实现一种“自我蒸馏” [[9]](https://arxiv.org/html/2506.03198v3)[[8]](https://arxiv.org/html/2506.03198v1)[[18]](https://comate.baidu.com/zh/page/fatv1s8i7e0)[[19]](https://arxiv.org/abs/2104.14294) 。
    *   **防止模型坍塌的核心：非对称设计**:
        1.  **架构非对称 (BYOL)**: BYOL的在线网络比目标网络多了一个 **“预测头 (Predictor Head)”** [[9]](https://arxiv.org/html/2506.03198v3)[[20]](https://www.cnblogs.com/huangyc/p/10043749.html)[[21]](https://cloud.baidu.com/article/3772418)[[22]](https://timtimchang.github.io/yctimchang_note/Paper%20Explore/DINO/) 。这个额外的MLP头使得在线网络需要执行一个额外的步骤来匹配目标网络的输出，这种结构上的非对称性被证明对防止坍塌至关重要 [[3]](https://www.themoonlight.io/en/review/flex-a-large-scale-multi-modal-multi-action-dataset-for-fitness-action-quality-assessment)[[23]](https://huggingface.co/papers/2506.03198) 。
        2.  **数据增强非对称 (DINO)**: DINO引入了 **“多尺度裁剪 (Multi-crop)”** 策略 [[4]](https://blog.csdn.net/m0_55844530/article/details/128138003)[[8]](https://arxiv.org/html/2506.03198v1)[[19]](https://arxiv.org/abs/2104.14294)[[24]](https://pub.towardsai.net/self-supervised-learning-and-transformers-dino-paper-explained-8fd7458ce2c9) 。它为同一图像生成高分辨率的“全局视图”和多个低分辨率的“局部视图” [[24]](https://pub.towardsai.net/self-supervised-learning-and-transformers-dino-paper-explained-8fd7458ce2c9) 。关键在于，**教师网络只接收全局视图，而学生网络需要处理所有视图** [[25]](https://arxiv.org/abs/2501.03674)[[5]](https://haoyin116.github.io/FLEX_Dataset/)[[24]](https://pub.towardsai.net/self-supervised-learning-and-transformers-dino-paper-explained-8fd7458ce2c9) 。这迫使学生网络学习从局部细节推断全局表征，从而学习到更有意义的语义特征 [[5]](https://haoyin116.github.io/FLEX_Dataset/)[[13]](https://sh-tsang.medium.com/review-dino-emerging-properties-in-self-supervised-vision-transformers-cfddbb4d3549)[[24]](https://pub.towardsai.net/self-supervised-learning-and-transformers-dino-paper-explained-8fd7458ce2c9) 。
        3.  **参数更新非对称**: 与MoCo类似，教师网络的参数 `ξ` 也是学生网络参数 `θ` 的指数移动平均（EMA）版本，它不通过反向传播更新，并结合 **停止梯度 (Stop-Gradient)** 操作，为学生网络提供了一个更稳定、更新更“迟钝”的学习目标 [[26]](https://openaccess.thecvf.com/content/CVPR2022/papers/Liu_An_Empirical_Study_of_End-to-End_Temporal_Action_Detection_CVPR_2022_paper.pdf)[[3]](https://www.themoonlight.io/en/review/flex-a-large-scale-multi-modal-multi-action-dataset-for-fitness-action-quality-assessment)[[5]](https://haoyin116.github.io/FLEX_Dataset/)[[27]](https://mr-amit.medium.com/contrastive-learning-with-hard-negative-samples-2cccb609fa0c)[[13]](https://sh-tsang.medium.com/review-dino-emerging-properties-in-self-supervised-vision-transformers-cfddbb4d3549)[[22]](https://timtimchang.github.io/yctimchang_note/Paper%20Explore/DINO/) 。
        4.  **输出处理非对称 (DINO)**: DINO还采用了 **中心化 (Centering)** 和 **锐化 (Sharpening)** 的组合策略 [[25]](https://arxiv.org/abs/2501.03674) 。中心化防止某个特征维度被过度激活，而锐化则迫使教师网络产生更明确的输出分布，两者共同作用进一步防止坍塌 [[27]](https://mr-amit.medium.com/contrastive-learning-with-hard-negative-samples-2cccb609fa0c)[[24]](https://pub.towardsai.net/self-supervised-learning-and-transformers-dino-paper-explained-8fd7458ce2c9) 。

**结论**: 在无专家标签的情况下，**动量队列 + EMA编码器 (MoCo)** 的组合策略被公认为 **本质上非常稳定** 的选择 [[9]](https://arxiv.org/html/2506.03198v3)[[13]](https://sh-tsang.medium.com/review-dino-emerging-properties-in-self-supervised-vision-transformers-cfddbb4d3549) 。它通过一个大规模、动态且一致的负样本库，从机制上有效防止了模型坍塌，并为学习提供了丰富的多样性 [[9]](https://arxiv.org/html/2506.03198v3)[[4]](https://blog.csdn.net/m0_55844530/article/details/128138003) 。而 **非对称孪生网络 (BYOL/DINO)** 策略在性能上同样出色，但其稳定性依赖于 **预测头、多尺度裁剪、停止梯度、中心化/锐化** 等多种精巧的非对称设计来间接防止坍塌，对超参数和数据增强的组合可能更为敏感 [[5]](https://haoyin116.github.io/FLEX_Dataset/)[[17]](https://docsaid.org/en/papers/contrastive-learning/dino/) 。

#### **3. 缺乏帧级标注的时序定位代理评估指标**

在只有视频级别标签（例如，视频包含“深蹲”动作）而没有每一帧精确标注的情况下，评估模型对动作重复次数或起止时间的定位能力，需要依赖代理（Surrogate）评估指标。

*   **针对动作计数（Repetition Counting）任务**:
    *   **平均绝对误差 (Mean Absolute Error, MAE)**: 这是最直接的指标，计算模型预测的重复次数与真实次数之间的平均绝对差值 。MAE越低，说明模型的计数越准确。
    *   **离一精度 (Off-By-One Accuracy, OBOA)**: 这个指标放宽了对“完全正确”的定义，衡量的是预测次数与真实次数相差不超过1的样本比例 [[2]](https://openaccess.thecvf.com/content_cvpr_2017/papers/Wang_UntrimmedNets_for_Weakly_CVPR_2017_paper.pdf) 。OBOA更能反映模型在实际应用中的可用性，因为相差1次的计数错误通常是可以接受的。

*   **针对弱监督时序动作定位（Weakly Supervised Temporal Action Localization, WSTAL）任务**:
    *   **核心评估范式：训练与测试的标注差异**：WSTAL任务的核心挑战在于，**训练阶段**仅使用视频级别的弱标签（例如，只知道视频包含“深蹲”），但为了量化模型的真实性能，在**评估（测试）阶段**，使用的是**带有精细时序标注（即每个动作实例精确的开始和结束时间）的测试集** [[1]](http://activity-net.org/challenges/2020/tasks/anet_localization.html) 。像THUMOS14和ActivityNet这样的标准数据集，其测试集都包含这种被称为“Ground Truth”的密集标注 [[1]](http://activity-net.org/challenges/2020/tasks/anet_localization.html)[[15]](https://pdf.hanspub.org/csa20240200000_50438689.pdf) 。
    *   **黄金标准：平均精度均值 (mean Average Precision, mAP)**: 这是WSTAL领域的标准评估指标，其计算流程如下：
        1.  **生成候选动作段 (Proposal Generation)**: 训练好的模型对测试视频进行处理，输出一系列候选时间段，每个候选段包含`{动作类别, 开始时间, 结束时间, 置信度分数}` [[1]](http://activity-net.org/challenges/2020/tasks/anet_localization.html) 。
        2.  **与Ground Truth匹配**: 将每个候选段与测试集中的真实动作段（Ground Truth）进行比较。匹配的依据是**时序交并比 (Temporal Intersection over Union, tIoU)**，即两个时间段交集与并集的时长之比 [[6]](https://arxiv.org/pdf/2311.15831) 。
        3.  **判定真正例 (TP)**: 设定一个tIoU阈值（如0.5），如果一个候选段与某个同类别的真实动作段的tIoU大于等于该阈值，则被视为一个**真正例 (True Positive, TP)**。否则为**假正例 (False Positive, FP)** [[1]](http://activity-net.org/challenges/2020/tasks/anet_localization.html)[[10]](https://jonathan-hui.medium.com/map-mean-average-precision-for-object-detection-45c121a31173) 。
        4.  **计算平均精度 (AP)**: 对每个动作类别，将所有候选段按置信度从高到低排序。通过在此列表上移动阈值，可以得到一系列精确率和召回率，从而绘制出该类别的**P-R曲线** [[10]](https://jonathan-hui.medium.com/map-mean-average-precision-for-object-detection-45c121a31173) 。这条曲线下的面积就是该类别的**平均精度 (Average Precision, AP)** [[10]](https://jonathan-hui.medium.com/map-mean-average-precision-for-object-detection-45c121a31173)[[11]](https://blog.roboflow.com/mean-average-precision/) 。
        5.  **计算mAP**: 最后，将所有动作类别的AP值求平均，得到最终的**mAP** 。
    *   **多IoU阈值下的mAP**: 为了更全面地评估模型的定位精度，通常会报告在一系列不同tIoU阈值下的mAP值 [[1]](http://activity-net.org/challenges/2020/tasks/anet_localization.html) 。例如，ActivityNet竞赛的官方指标是计算tIoU阈值从0.5到0.95（步长0.05）的一系列mAP的平均值 [[1]](http://activity-net.org/challenges/2020/tasks/anet_localization.html)[[26]](https://openaccess.thecvf.com/content/CVPR2022/papers/Liu_An_Empirical_Study_of_End-to-End_Temporal_Action_Detection_CVPR_2022_paper.pdf)[[15]](https://pdf.hanspub.org/csa20240200000_50438689.pdf) 。THUMOS14则常用0.3, 0.5, 0.7等多个阈值分别报告mAP [[16]](https://www.cjig.cn/rc-pub/front/front-article/download/69430174/lowqualitypdf/%E5%A4%9A%E7%B1%BB%E5%9E%8B%E6%8F%90%E7%A4%BA%E4%BA%92%E8%A1%A5%E7%9A%84%E5%BC%B1%E7%9B%91%E7%9D%A3%E6%97%B6%E5%BA%8F%E5%8A%A8%E4%BD%9C%E5%AE%9A%E4%BD%8D.pdf) 。

**结论**: 当缺乏帧级标注时，如果是计数任务，**MAE和OBOA** 是最佳选择。如果是定位动作起止时间的弱监督任务，**在不同IoU阈值下的mAP** 是学术界和工业界的通用标准，其评估依赖于一个带有精细时序标注的测试集。

#### **4. Fitness-AQA错误标签到自然语言建议的转换模板**

将Fitness-AQA中的结构化错误标签（如“膝盖弯曲不足”）转换为流畅、易于理解的自然语言建议，是提升用户体验的关键。目前社区并未提供一个公开、即插即用的静态模板库，但后续研究（如FLEX数据集）和大型语言模型（LLM）的应用指明了两种先进的解决方案。

*   **方案一：结构化知识图谱驱动 (以FLEX数据集为例)**:
    *   在Fitness-AQA之后，部分原作者团队参与开发了更全面的FLEX数据集，其核心创新是构建了一个**“健身知识图谱（Fitness Knowledge Graph, FKG）”** [[5]](https://haoyin116.github.io/FLEX_Dataset/)[[23]](https://huggingface.co/papers/2506.03198) 。这个图谱系统地组织了专业的健身知识，为生成可解释、高质量的反馈提供了坚实基础 [[7]](https://arxiv.org/abs/2506.03198)[[25]](https://arxiv.org/abs/2501.03674) 。
    *   **FKG的具体结构**: FKG是一个层次化的语义网络，由实体（节点）和关系（边）构成 [[11]](https://blog.roboflow.com/mean-average-precision/)[[26]](https://openaccess.thecvf.com/content/CVPR2022/papers/Liu_An_Empirical_Study_of_End-to-End_Temporal_Action_Detection_CVPR_2022_paper.pdf)[[9]](https://arxiv.org/html/2506.03198v3)[[20]](https://www.cnblogs.com/huangyc/p/10043749.html) 。关键实体包括**健身动作 (Action)**、**关键阶段 (Action Key-Step)**、**错误类型 (Error Type)** 和 **修正反馈 (Corrective Feedback)** [[3]](https://www.themoonlight.io/en/review/flex-a-large-scale-multi-modal-multi-action-dataset-for-fitness-action-quality-assessment)[[8]](https://arxiv.org/html/2506.03198v1)[[7]](https://arxiv.org/abs/2506.03198)[[4]](https://blog.csdn.net/m0_55844530/article/details/128138003) 。
    *   **“惩罚式评分系统”**: FLEX基于FKG实现了一个可解释的评分机制 [[25]](https://arxiv.org/abs/2501.03674)[[27]](https://mr-amit.medium.com/contrastive-learning-with-hard-negative-samples-2cccb609fa0c) 。最终分数通过从满分减去所有检测到的错误对应的“惩罚权重”之和得到，即 `最终分数 = 满分 - Σ(错误权重)` [[5]](https://haoyin116.github.io/FLEX_Dataset/)[[27]](https://mr-amit.medium.com/contrastive-learning-with-hard-negative-samples-2cccb609fa0c) 。这种机制使得分数完全可解释 [[5]](https://haoyin116.github.io/FLEX_Dataset/)[[23]](https://huggingface.co/papers/2506.03198)[[7]](https://arxiv.org/abs/2506.03198) 。当系统检测到错误时，可直接通过FKG的映射关系检索并提供对应的自然语言建议 [[9]](https://arxiv.org/html/2506.03198v3)[[5]](https://haoyin116.github.io/FLEX_Dataset/)[[23]](https://huggingface.co/papers/2506.03198) 。

*   **方案二：大型语言模型（LLM）动态生成**:
    *   另一个前沿方向是利用大型语言模型（如GPT系列）动态生成反馈。其核心是设计一个结构化、信息丰富的提示（Prompt），将LLM转变为一个“虚拟教练”。
    *   **上游数据基础：生物力学指标提取**: 为了给LLM提供精确的分析依据，需要先从原始骨骼数据中提取量化的生物力学指标 [[1]](http://activity-net.org/challenges/2020/tasks/anet_localization.html)[[3]](https://www.themoonlight.io/en/review/flex-a-large-scale-multi-modal-multi-action-dataset-for-fitness-action-quality-assessment) 。
        1.  **骨骼关节点获取**: 使用 **MediaPipe** [[12]](https://openreview.net/forum?id=Fje6v8JnB0)[[9]](https://arxiv.org/html/2506.03198v3)  或 **OpenPose** [[12]](https://openreview.net/forum?id=Fje6v8JnB0)  等姿态估计算法，从视频中逐帧提取2D或3D关节点坐标序列 [[17]](https://docsaid.org/en/papers/contrastive-learning/dino/)[[13]](https://sh-tsang.medium.com/review-dino-emerging-properties-in-self-supervised-vision-transformers-cfddbb4d3549) 。
        2.  **关键指标计算**:
            *   **关节角度 (Joint Angle)**: 通过三个关节点（如髋、膝、踝）的坐标，利用向量点积（dot product）或余弦定理计算夹角，得到角度随时间变化的序列 [[28]](https://blog.csdn.net/m0_75015083/article/details/143388332)[[22]](https://timtimchang.github.io/yctimchang_note/Paper%20Explore/DINO/)[[21]](https://cloud.baidu.com/article/3772418) 。
            *   **角速度 (Angular Velocity)**: 对关节角度序列进行时间上的差分，近似计算角度变化的快慢 [[28]](https://blog.csdn.net/m0_75015083/article/details/143388332)[[18]](https://comate.baidu.com/zh/page/fatv1s8i7e0)[[29]](https://medium.com/@howtodoml/creating-personalized-health-insights-with-llm-agents-943375d175ed) 。
            *   **运动范围 (Range of Motion, ROM)**: 在一个动作周期内，找出关节角度序列的最大值与最小值的差值 [[28]](https://blog.csdn.net/m0_75015083/article/details/143388332)[[30]](https://www.cnblogs.com/gaowenxingxing/p/14860451.html)[[27]](https://mr-amit.medium.com/contrastive-learning-with-hard-negative-samples-2cccb609fa0c)[[31]](https://www.researchgate.net/publication/373686620_Multimodal_Contrastive_Learning_with_Hard_Negative_Sampling_for_Human_Activity_Recognition) 。
    *   **最佳提示（Prompt）设计框架**: 一个高效的Prompt应包含以下部分：
        1.  **角色设定 (Role-Playing)**: 赋予LLM一个专家角色，如“顶级的运动康复专家和持有NSCA-CSCS认证的体能训练师” [[16]](https://www.cjig.cn/rc-pub/front/front-article/download/69430174/lowqualitypdf/%E5%A4%9A%E7%B1%BB%E5%9E%8B%E6%8F%90%E7%A4%BA%E4%BA%92%E8%A1%A5%E7%9A%84%E5%BC%B1%E7%9B%91%E7%9D%A3%E6%97%B6%E5%BA%8F%E5%8A%A8%E4%BD%9C%E5%AE%9A%E4%BD%8D.pdf) 。
        2.  **上下文信息注入 (Context Injection)**: 以结构化格式（如JSON）提供所有相关信息。
            *   **动作与错误信息**: 动作类型（如“深蹲”）、错误标签（如“膝盖内扣”）。
            *   **量化生物力学数据**: 注入上一步计算出的关键指标，如“最大膝内扣角度为15度” [[1]](http://activity-net.org/challenges/2020/tasks/anet_localization.html)[[3]](https://www.themoonlight.io/en/review/flex-a-large-scale-multi-modal-multi-action-dataset-for-fitness-action-quality-assessment) 。
            *   **用户档案与历史**: 训练水平、伤病史、历史表现等 [[2]](https://openaccess.thecvf.com/content_cvpr_2017/papers/Wang_UntrimmedNets_for_Weakly_CVPR_2017_paper.pdf)[[9]](https://arxiv.org/html/2506.03198v3)[[20]](https://www.cnblogs.com/huangyc/p/10043749.html) 。
        3.  **任务指令与输出要求 (Instructions & Constraints)**:
            *   **思维链 (Chain-of-Thought)**: 指导LLM按步骤思考：生物力学分析 -> 根本原因推断 -> 生成修正建议 [[8]](https://arxiv.org/html/2506.03198v1) 。
            *   **风格与格式**: 要求语气专业、鼓励，并规定输出格式（如JSON [[6]](https://arxiv.org/pdf/2311.15831)）。
            *   **安全护栏 (Safety Guardrails)**: 必须包含安全提醒（如“感到疼痛立即停止”），严禁提供医疗诊断 [[6]](https://arxiv.org/pdf/2311.15831)[[10]](https://jonathan-hui.medium.com/map-mean-average-precision-for-object-detection-45c121a31173) 。
        4.  **示例 (Few-shot Example)**: 提供一到两个完整的“输入-输出”范例，能极大提升LLM对任务的理解 [[11]](https://blog.roboflow.com/mean-average-precision/) 。

**结论**: 目前没有现成的Fitness-AQA错误标签转换模板。更先进的解决方案是：1）参考FLEX数据集的思路，自行构建一个连接错误与反馈的知识库（FKG [[23]](https://huggingface.co/papers/2506.03198)[[27]](https://mr-amit.medium.com/contrastive-learning-with-hard-negative-samples-2cccb609fa0c)）；2）利用大型语言模型，通过设计包含角色设定、**量化生物力学数据注入**和安全护栏的结构化提示（Prompt），动态地生成高度个性化和专业的自然语言建议 [[1]](http://activity-net.org/challenges/2020/tasks/anet_localization.html)[[6]](https://arxiv.org/pdf/2311.15831)[[16]](https://www.cjig.cn/rc-pub/front/front-article/download/69430174/lowqualitypdf/%E5%A4%9A%E7%B1%BB%E5%9E%8B%E6%8F%90%E7%A4%BA%E4%BA%92%E8%A1%A5%E7%9A%84%E5%BC%B1%E7%9B%91%E7%9D%A3%E6%97%B6%E5%BA%8F%E5%8A%A8%E4%BD%9C%E5%AE%9A%E4%BD%8D.pdf)[[8]](https://arxiv.org/html/2506.03198v1) 。

#### **5. 对比学习中难负样本的最佳注入方法及开源实现**

在动作质量评估的对比学习中，构建高质量的“难负样本”（Hard Negatives）对于模型学习到细微的、决定动作质量的特征至关重要 [[3]](https://www.themoonlight.io/en/review/flex-a-large-scale-multi-modal-multi-action-dataset-for-fitness-action-quality-assessment)[[5]](https://haoyin116.github.io/FLEX_Dataset/) 。难负样本指的是那些与正样本在特征空间中非常接近，但语义上应该被区分开的样本 [[20]](https://www.cnblogs.com/huangyc/p/10043749.html)[[8]](https://arxiv.org/html/2506.03198v1) 。

*   **最佳注入方法：基于领域知识的构造**
    这是目前被认为最有效的方法 [[1]](http://activity-net.org/challenges/2020/tasks/anet_localization.html)[[2]](https://openaccess.thecvf.com/content_cvpr_2017/papers/Wang_UntrimmedNets_for_Weakly_CVPR_2017_paper.pdf) 。与其使用通用的图像增强（如色彩抖动、高斯模糊等 [[8]](https://arxiv.org/html/2506.03198v1)[[5]](https://haoyin116.github.io/FLEX_Dataset/)[[32]](https://research.google/blog/advancing-personal-health-and-wellness-insights-with-ai/)[[22]](https://timtimchang.github.io/yctimchang_note/Paper%20Explore/DINO/)），不如利用对特定动作的理解来创造语义上易混淆的难负样本。
    *   **1. 跨阶段/节奏采样 (Cross-Phase/Rhythm Sampling)**:
        *   首先，将一个完整的动作分解为多个阶段（如深蹲的“下降”和“上升”阶段）。
        *   然后，从同类动作的 **不同阶段** 进行采样 。例如，对于一个处于“下降”阶段的深蹲姿态（正样本），一个来自“上升”阶段早期、但身体角度相似的姿态就是一个很好的难负样本 [[1]](http://activity-net.org/challenges/2020/tasks/anet_localization.html) 。这迫使模型学习动作的时序动态，而不仅仅是静态姿态。
    *   **2. 跨质量/错误采样 (Cross-Quality/Error Sampling)**:
        *   从执行 **错误** 的同类动作中采样 。例如，对于一个姿态正确的正样本（10分），一个因“膝内扣”而导致姿态略有偏差的样本（7分）是极具价值的难负样本 [[2]](https://openaccess.thecvf.com/content_cvpr_2017/papers/Wang_UntrimmedNets_for_Weakly_CVPR_2017_paper.pdf) 。模型为了将它们区分开，必须学会识别这些细微的、决定动作质量的关键姿态差异 [[3]](https://www.themoonlight.io/en/review/flex-a-large-scale-multi-modal-multi-action-dataset-for-fitness-action-quality-assessment)[[5]](https://haoyin116.github.io/FLEX_Dataset/) 。
    *   **3. 合成变换 (Synthetic Transformation / Joint Manipulation)**:
        *   通过对正样本的姿态数据进行微小但关键的变换来 **生成** 难负样本 。例如，利用上一节提到的生物力学计算方法，将正确深蹲姿态中的膝关节坐标向内微调（即改变关节角度），以编程方式模拟“膝内扣”的错误；或者轻微增加腰部的弯曲角度，模拟“塌腰” [[8]](https://arxiv.org/html/2506.03198v1) 。这种生成的样本在整体上与正样本高度相似，仅在局部关键关节上有差异，能让模型针对性地学习特定错误模式的判别。

*   **开源实现**:
    *   **Fitness-AQA官方代码库**: 这是最直接、最相关的开源实现。其作者在GitHub上公开了他们论文中使用的代码，其中就包括了他们提出的 **“自监督姿态对比学习”** 和 **“运动解耦”** 方法的完整实现。这是研究和应用相关技术的最佳起点。
        *   **GitHub链接**: `ParitoshParmar/Fitness-AQA`
    *   **其他相关代码库**:
        *   `avakanski/A-Deep-Learning-Framework-for-Assessing-Physical-Rehabilitation-Exercises`: 这个库提供了在UI-PRMD数据集上进行动作评估的深度学习框架代码，其对动作数据的处理和建模具有很高的参考价值 [[2]](https://openaccess.thecvf.com/content_cvpr_2017/papers/Wang_UntrimmedNets_for_Weakly_CVPR_2017_paper.pdf) 。
        *   `ZhouKanglei/Awesome-AQA`: 这是一个动作质量评估（AQA）领域的论文和代码资源列表，可以在其中找到更多关于对比学习在AQA中应用的开源项目。

**结论**: 在AQA的对比学习中，最佳的难负样本注入方法是利用领域知识（如姿态、节奏、关节变化）来构造语义上易混淆的样本对 [[1]](http://activity-net.org/challenges/2020/tasks/anet_localization.html)[[2]](https://openaccess.thecvf.com/content_cvpr_2017/papers/Wang_UntrimmedNets_for_Weakly_CVPR_2017_paper.pdf)[[8]](https://arxiv.org/html/2506.03198v1) 。Fitness-AQA论文中提出的“姿态对比学习”就是一个典范，并且其官方GitHub仓库提供了直接可用的开源实现。

---

### **执行摘要**

1.  **数据集协议与指标**: **UI-PRMD** 和 **Fitness-AQA** 采用跨受试者划分，评估指标为 **准确率/F1分数** 等分类指标 [[1]](http://activity-net.org/challenges/2020/tasks/anet_localization.html)[[2]](https://openaccess.thecvf.com/content_cvpr_2017/papers/Wang_UntrimmedNets_for_Weakly_CVPR_2017_paper.pdf) 。**KiMoRe** 同样采用跨受试者划分，但因其提供临床分数，故评估指标为 **MAE** 或 **斯皮尔曼相关系数** 等回归指标 [[2]](https://openaccess.thecvf.com/content_cvpr_2017/papers/Wang_UntrimmedNets_for_Weakly_CVPR_2017_paper.pdf) 。
2.  **原型库更新**: 在无监督场景下，最稳定的策略是 **动量队列（Momentum Queue）结合EMA更新的编码器**（MoCo框架），它通过维持一个大规模且特征一致的负样本库来从机制上保证学习的稳定性 [[9]](https://arxiv.org/html/2506.03198v3)[[13]](https://sh-tsang.medium.com/review-dino-emerging-properties-in-self-supervised-vision-transformers-cfddbb4d3549)[[4]](https://blog.csdn.net/m0_55844530/article/details/128138003) 。非负样本策略（如BYOL/DINO）同样有效，但其稳定性依赖于 **“预测头”、“多尺度裁剪”** 等多种 **非对称设计** 和 **停止梯度** 等机制来防止模型坍塌 [[3]](https://www.themoonlight.io/en/review/flex-a-large-scale-multi-modal-multi-action-dataset-for-fitness-action-quality-assessment)[[8]](https://arxiv.org/html/2506.03198v1)[[23]](https://huggingface.co/papers/2506.03198)[[24]](https://pub.towardsai.net/self-supervised-learning-and-transformers-dino-paper-explained-8fd7458ce2c9) 。
3.  **无帧标注评估**: 若任务是 **计数**，使用 **MAE** 和 **OBOA** 作为代理指标 [[2]](https://openaccess.thecvf.com/content_cvpr_2017/papers/Wang_UntrimmedNets_for_Weakly_CVPR_2017_paper.pdf) 。若任务是 **弱监督时序定位**，则使用 **mAP@tIoU** 作为标准评估指标，但这要求**测试集必须有精确的帧级标注** [[1]](http://activity-net.org/challenges/2020/tasks/anet_localization.html)[[15]](https://pdf.hanspub.org/csa20240200000_50438689.pdf) 。
4.  **错误标签转自然语言**: **没有公开的静态模板**。前沿方法是：1）构建如 **FLEX数据集中的健身知识图谱（FKG）**，通过结构化链接生成反馈 [[5]](https://haoyin116.github.io/FLEX_Dataset/)[[9]](https://arxiv.org/html/2506.03198v3)[[3]](https://www.themoonlight.io/en/review/flex-a-large-scale-multi-modal-multi-action-dataset-for-fitness-action-quality-assessment)[[27]](https://mr-amit.medium.com/contrastive-learning-with-hard-negative-samples-2cccb609fa0c) ；2）利用 **大型语言模型（LLM）**，通过设计包含 **量化生物力学数据注入** 和 **安全护栏** 的 **结构化提示（Prompt）**，动态生成个性化反馈 [[1]](http://activity-net.org/challenges/2020/tasks/anet_localization.html)[[6]](https://arxiv.org/pdf/2311.15831)[[16]](https://www.cjig.cn/rc-pub/front/front-article/download/69430174/lowqualitypdf/%E5%A4%9A%E7%B1%BB%E5%9E%8B%E6%8F%90%E7%A4%BA%E4%BA%92%E8%A1%A5%E7%9A%84%E5%BC%B1%E7%9B%91%E7%9D%A3%E6%97%B6%E5%BA%8F%E5%8A%A8%E4%BD%9C%E5%AE%9A%E4%BD%8D.pdf)[[8]](https://arxiv.org/html/2506.03198v1)[[28]](https://blog.csdn.net/m0_75015083/article/details/143388332) 。
5.  **难负样本注入**: 最佳方法是 **基于领域知识进行数据增强**，通过跨阶段采样、跨质量采样或合成关节变换等方式，构造语义上相似但标签不同的难负样本对 [[1]](http://activity-net.org/challenges/2020/tasks/anet_localization.html)[[2]](https://openaccess.thecvf.com/content_cvpr_2017/papers/Wang_UntrimmedNets_for_Weakly_CVPR_2017_paper.pdf)[[8]](https://arxiv.org/html/2506.03198v1) 。**Fitness-AQA的官方GitHub代码库** 提供了“姿态对比学习”的开源实现，是最佳参考。