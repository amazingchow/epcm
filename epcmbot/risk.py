"""Structured risk assessment for the EPCM strategy."""

from __future__ import annotations

from epcmbot.schemas import RiskNote


def generate_risk_report() -> list[RiskNote]:
    """Return the main research and deployment risks highlighted by the paper."""

    return [
        RiskNote(
            category="过拟合与样本选择偏差",
            description="模型在单一交易所、单一频率和固定预测窗口上训练，可能只学到样本期内有效的微观结构噪声。",
            mitigation="坚持滚动前向验证，保留 purge window，并对不同资产、阈值和时间窗口做稳健性复核。",
        ),
        RiskNote(
            category="延迟与滑点",
            description="论文回测未显式建模网络延迟、撮合抖动和队列位置，真实吃单收益通常低于回测。",
            mitigation="上线前加入延迟冲击、额外手续费和最差成交价情景分析。",
        ),
        RiskNote(
            category="流动性蒸发",
            description="极端行情下盘口顶部深度会迅速消失，固定名义仓位可能高估可成交容量。",
            mitigation="按实时深度限制下单规模，并在价差显著扩大时暂停策略。",
        ),
        RiskNote(
            category="逆向选择",
            description="做市逻辑在单边趋势或闪崩中容易不断接到不利成交，出现库存失控和大额回撤。",
            mitigation="动态扩张报价、设置库存上限，并用信号强度和波动状态联动做市开关。",
        ),
        RiskNote(
            category="策略同质化",
            description="若大量参与者都使用失衡驱动的短线模型，信号会相互强化并放大价格冲击。",
            mitigation="降低在极端失衡区间的杠杆暴露，并监控市场整体拥挤度代理变量。",
        ),
        RiskNote(
            category="浅层大单诱导与操纵",
            description="浅层盘口上的大额虚假挂单可能瞬时扭曲失衡因子，从而诱发错误交易。",
            mitigation="对异常单笔挂单设置鲁棒过滤，并增加更长时间尺度的一致性确认。",
        ),
    ]


def render_risk_report_markdown() -> str:
    """Render the risk report as Markdown for NOTE or CLI output."""

    sections = ["## 风险提示"]
    for note in generate_risk_report():
        sections.append(f"- **{note.category}**：{note.description} 缓释建议：{note.mitigation}")
    return "\n".join(sections)
