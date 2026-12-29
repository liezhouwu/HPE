"""Locate evidence in source, without importing or executing historical code."""
from audit_guard import stage_file, GEMINI


def collect():
    def locate(name, phrase):
        path=stage_file(name)
        lines=path.read_text(encoding='utf-8-sig').splitlines()
        matches=[i for i,line in enumerate(lines,1) if phrase in line]
        if len(matches)!=1:
            raise ValueError((name,phrase,matches))
        return f'{path.relative_to(GEMINI).as_posix()}:{matches[0]}'
    def refs(*items):
        return [locate(*x) for x in items]
    return [
        dict(question='有符号特征公式', evidence=refs(('features.py','np.hanning(128)'),('features.py','PACKETS ='),('features.py','z = fft.fft'),('features.py','p = (z.real'),('features.py','np.quantile(value')),
             conclusion='直接对 H 做每链路窗内复均值减除 + 128 包 Hann FFT；没有跨天线共轭乘积。先取 |FFT|²，再跨 114 个子载波平均，故不是复数相消。保留非 DC ±1…±24 bins；log1p 后减录制 p10。窗内去 DC 不等同于完整多径/CFO 清洗。'),
        dict(question='为何 A3 与 B1 翻转时 Root 恰好不变', evidence=refs(('training.py',"if control=='doppler_flip'"),('neural.py','return x.flip'),('neural.py','return root+self.root_head'),('neural.py','if self.root_adapter is not None'),('episodes.py','not joint and not torch.equal'),('report.md','A3_K9_DualStream_ResV2/doppler_flip | root_err_mm'),('report.md','B1_K1_Adapter_RelOnly/doppler_flip | root_err_mm')),
             conclusion='翻转的是整个动态输入的有符号频轴，不是只调用 Rel。A3 的 RootHead 只读空间编码 s，B1 没有 root_adapter 且断言固定 EB 根逐位不变。0/30 不能证伪原始 CSI 的方向信息。A1 的 RootHead 会读动态编码。'),
        dict(question='输入丢弃的维度', evidence=refs(('features.py','SPATIAL ='),('features.py','np.concatenate((f3,f1)'),('features.py','PACKETS ='),('neural.py','class SpatialCKMEncoder'),('neural.py','stride=(2,1)'),('neural.py','self.proj = nn.Linear(32*6,96)')),
             conclusion='动态流留 50 个窗中心、3 天线和 48 个功率 bin，丢包级波形、FFT 复相位及 114 子载波身份；三层卷积再把 48 个频点压到 6 个，时间轴仍为 50。空间流已是 F3/F1 的 339 维段内局部统计（CIR/PDP 与幅值轮廓/天线比），不保留逐包复相位、原样全子载波复数张量或其余 247 个中心；LayerNorm/线性投影为 64，TCN 不降采样时间。')]

