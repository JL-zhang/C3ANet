from typing import Optional, Sequence, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class ARConv(nn.Module):
    def __init__(self, inc: int, outc: int, kernel_size: int = 3, padding: int = 1, stride: int = 1):
        super().__init__()
        self.inc = inc
        self.outc = outc
        self.kernel_size = kernel_size
        self.padding = padding
        self.stride = stride
        self.i_list = [33]
        self.convs = nn.ModuleList(
            [nn.Conv2d(inc, outc, kernel_size=(3, 3), stride=(3, 3), padding=0)]
        )
        self.m_conv = nn.Sequential(
            nn.Conv2d(inc, outc, kernel_size=3, padding=1, stride=stride),
            nn.LeakyReLU(),
            nn.Dropout2d(0.3),
            nn.Conv2d(outc, outc, kernel_size=3, padding=1, stride=stride),
            nn.LeakyReLU(),
            nn.Dropout2d(0.3),
            nn.Conv2d(outc, outc, kernel_size=3, padding=1, stride=stride),
            nn.Tanh(),
        )
        self.b_conv = nn.Sequential(
            nn.Conv2d(inc, outc, kernel_size=3, padding=1, stride=stride),
            nn.LeakyReLU(),
            nn.Dropout2d(0.3),
            nn.Conv2d(outc, outc, kernel_size=3, padding=1, stride=stride),
            nn.LeakyReLU(),
            nn.Dropout2d(0.3),
            nn.Conv2d(outc, outc, kernel_size=3, padding=1, stride=stride),
        )
        self.p_conv = nn.Sequential(
            nn.Conv2d(inc, inc, kernel_size=3, padding=1, stride=stride),
            nn.BatchNorm2d(inc),
            nn.LeakyReLU(),
            nn.Dropout2d(0),
            nn.Conv2d(inc, inc, kernel_size=3, padding=1, stride=stride),
            nn.BatchNorm2d(inc),
            nn.LeakyReLU(),
        )
        self.l_conv = nn.Sequential(
            nn.Conv2d(inc, 1, kernel_size=3, padding=1, stride=stride),
            nn.BatchNorm2d(1),
            nn.LeakyReLU(),
            nn.Dropout2d(0),
            nn.Conv2d(1, 1, 1),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )
        self.w_conv = nn.Sequential(
            nn.Conv2d(inc, 1, kernel_size=3, padding=1, stride=stride),
            nn.BatchNorm2d(1),
            nn.LeakyReLU(),
            nn.Dropout2d(0),
            nn.Conv2d(1, 1, 1),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )
        self.dropout1 = nn.Dropout(0.3)
        self.dropout2 = nn.Dropout2d(0.3)
        self.reserved_NXY = nn.Parameter(torch.tensor([3, 3], dtype=torch.int32), requires_grad=False)

    def forward(self, x: torch.Tensor, epoch: int = 50, hw_range: Sequence[int] = (1, 3)) -> torch.Tensor:
        m = self.m_conv(x)
        bias = self.b_conv(x)
        offset = self.p_conv(x * 100)
        l = self.l_conv(offset) * (hw_range[1] - 1) + 1
        w = self.w_conv(offset) * (hw_range[1] - 1) + 1

        N_X, N_Y = 3, 3
        N = N_X * N_Y
        l = l.repeat([1, N, 1, 1])
        w = w.repeat([1, N, 1, 1])
        offset = torch.cat((l, w), dim=1)
        dtype = offset.data.type()

        p = self._get_p(offset, dtype, N_X, N_Y)
        p = p.contiguous().permute(0, 2, 3, 1)

        q_lt = p.detach().floor()
        q_rb = q_lt + 1
        q_lt = torch.cat(
            [
                torch.clamp(q_lt[..., :N], 0, x.size(2) - 1),
                torch.clamp(q_lt[..., N:], 0, x.size(3) - 1),
            ],
            dim=-1,
        ).long()
        q_rb = torch.cat(
            [
                torch.clamp(q_rb[..., :N], 0, x.size(2) - 1),
                torch.clamp(q_rb[..., N:], 0, x.size(3) - 1),
            ],
            dim=-1,
        ).long()
        q_lb = torch.cat([q_lt[..., :N], q_rb[..., N:]], dim=-1)
        q_rt = torch.cat([q_rb[..., :N], q_lt[..., N:]], dim=-1)

        g_lt = (1 + (q_lt[..., :N].type_as(p) - p[..., :N])) * (1 + (q_lt[..., N:].type_as(p) - p[..., N:]))
        g_rb = (1 - (q_rb[..., :N].type_as(p) - p[..., :N])) * (1 - (q_rb[..., N:].type_as(p) - p[..., N:]))
        g_lb = (1 + (q_lb[..., :N].type_as(p) - p[..., :N])) * (1 - (q_lb[..., N:].type_as(p) - p[..., N:]))
        g_rt = (1 - (q_rt[..., :N].type_as(p) - p[..., :N])) * (1 + (q_rt[..., N:].type_as(p) - p[..., N:]))

        x_q_lt = self._get_x_q(x, q_lt, N)
        x_q_rb = self._get_x_q(x, q_rb, N)
        x_q_lb = self._get_x_q(x, q_lb, N)
        x_q_rt = self._get_x_q(x, q_rt, N)

        x_offset = (
            g_lt.unsqueeze(dim=1) * x_q_lt
            + g_rb.unsqueeze(dim=1) * x_q_rb
            + g_lb.unsqueeze(dim=1) * x_q_lb
            + g_rt.unsqueeze(dim=1) * x_q_rt
        )
        x_offset = self._reshape_x_offset(x_offset, N_X, N_Y)
        x_offset = self.dropout2(x_offset)
        x_offset = self.convs[0](x_offset)
        return x_offset * m + bias

    def _get_p_n(self, N, dtype, n_x, n_y):
        p_n_x, p_n_y = torch.meshgrid(
            torch.arange(-(n_x - 1) // 2, (n_x - 1) // 2 + 1),
            torch.arange(-(n_y - 1) // 2, (n_y - 1) // 2 + 1),
            indexing="ij",
        )
        p_n = torch.cat([torch.flatten(p_n_x), torch.flatten(p_n_y)], 0)
        return p_n.view(1, 2 * N, 1, 1).type(dtype)

    def _get_p_0(self, h, w, N, dtype):
        p_0_x, p_0_y = torch.meshgrid(
            torch.arange(1, h * self.stride + 1, self.stride),
            torch.arange(1, w * self.stride + 1, self.stride),
            indexing="ij",
        )
        p_0_x = torch.flatten(p_0_x).view(1, 1, h, w).repeat(1, N, 1, 1)
        p_0_y = torch.flatten(p_0_y).view(1, 1, h, w).repeat(1, N, 1, 1)
        return torch.cat([p_0_x, p_0_y], 1).type(dtype)

    def _get_p(self, offset, dtype, n_x, n_y):
        N, h, w = offset.size(1) // 2, offset.size(2), offset.size(3)
        L, W = offset.split([N, N], dim=1)
        offsett = torch.cat([L / n_x, W / n_y], dim=1)
        p_n = self._get_p_n(N, dtype, n_x, n_y).repeat([1, 1, h, w])
        p_0 = self._get_p_0(h, w, N, dtype)
        return p_0 + offsett * p_n

    @staticmethod
    def _get_x_q(x, q, N):
        b, h, w, _ = q.size()
        padded_w = x.size(3)
        c = x.size(1)
        x = x.contiguous().view(b, c, -1)
        index = q[..., :N] * padded_w + q[..., N:]
        index = index.contiguous().unsqueeze(dim=1).expand(-1, c, -1, -1, -1).contiguous().view(b, c, -1)
        return x.gather(dim=-1, index=index).contiguous().view(b, c, h, w, N)

    @staticmethod
    def _reshape_x_offset(x_offset, n_x, n_y):
        b, c, h, w, N = x_offset.size()
        x_offset = torch.cat(
            [x_offset[..., s : s + n_y].contiguous().view(b, c, h, w * n_y) for s in range(0, N, n_y)],
            dim=-1,
        )
        return x_offset.contiguous().view(b, c, h * n_x, w * n_y)


class CBR(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, stride: int = 1, dilation: int = 1, bias: bool = False):
        super().__init__()
        padding = ((kernel_size - 1) // 2) * dilation
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation, bias=bias),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class BERM(nn.Module):
    def __init__(self, in_channels: int, mid_channels: Optional[int] = None):
        super().__init__()
        mid = mid_channels or in_channels
        self.dconv1 = nn.Sequential(nn.Conv2d(in_channels, in_channels, 3, padding=1, dilation=1, bias=False), nn.BatchNorm2d(in_channels), nn.ReLU(inplace=True))
        self.dconv3 = nn.Sequential(nn.Conv2d(in_channels, in_channels, 3, padding=3, dilation=3, bias=False), nn.BatchNorm2d(in_channels), nn.ReLU(inplace=True))
        self.dconv5 = nn.Sequential(nn.Conv2d(in_channels, in_channels, 3, padding=5, dilation=5, bias=False), nn.BatchNorm2d(in_channels), nn.ReLU(inplace=True))
        self.cbr3_1 = CBR(in_channels, mid, kernel_size=3)
        self.cbr3_2 = CBR(mid, mid, kernel_size=3)
        self.cbr1_1 = CBR(mid, mid // 2 if mid >= 2 else 1, kernel_size=1)
        self.head = nn.Conv2d(mid // 2 if mid >= 2 else 1, 1, kernel_size=1, bias=True)

    def forward(self, i_n: torch.Tensor) -> torch.Tensor:
        i_d = self.dconv1(i_n) + self.dconv3(i_n) + self.dconv5(i_n)
        feat = self.cbr3_2(self.cbr3_1(i_d))
        return torch.sigmoid(self.head(self.cbr1_1(feat)))


class CCAM(nn.Module):
    def __init__(self, channels: int, arconv_hw_range: Tuple[int, int] = (1, 3)):
        super().__init__()
        self.channels = channels
        self.arconv_hw_range = list(arconv_hw_range)
        self.weight_depth = nn.Conv2d(channels + 1, channels, kernel_size=1, bias=True)
        self.weight_edge = nn.Conv2d(channels * 2, channels, kernel_size=1, bias=True)
        self.depth_proj = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.wa_fuse = CBR(channels * 2, channels, kernel_size=1)
        self.arconv = ARConv(inc=channels * 2, outc=channels)
        self.ica_norm = nn.BatchNorm2d(channels)

    def forward(self, i_n: torch.Tensor, e_n: torch.Tensor, d_n: torch.Tensor, epoch: int = 50):
        if e_n.shape[-2:] != i_n.shape[-2:]:
            e_n = F.interpolate(e_n, size=i_n.shape[-2:], mode="bilinear", align_corners=False)
        if d_n.shape[-2:] != i_n.shape[-2:]:
            d_n = F.interpolate(d_n, size=i_n.shape[-2:], mode="bilinear", align_corners=False)

        w_d = torch.sigmoid(self.weight_depth(torch.cat([i_n, e_n], dim=1)))
        w_e = torch.sigmoid(self.weight_edge(torch.cat([i_n, d_n], dim=1)))
        de_n = w_d * self.depth_proj(d_n) + w_e * (e_n * i_n)
        f_wa = self.wa_fuse(torch.cat([de_n, i_n], dim=1))

        ica_in = torch.cat([d_n + i_n, i_n * e_n], dim=1)
        f_ar = self.ica_norm(self.arconv(ica_in, epoch, self.arconv_hw_range))
        return f_ar + f_wa, w_d, w_e


class RRM(nn.Module):
    def __init__(self, low_channels: int, high_channels: int, out_channels: int, pool_ratio: int = 4):
        super().__init__()
        self.pool_ratio = pool_ratio
        self.agg = CBR(low_channels + high_channels, out_channels, kernel_size=3)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.gmp = nn.AdaptiveMaxPool2d(1)
        self.ga_conv = CBR(out_channels, out_channels, kernel_size=3)
        self.cap = nn.AdaptiveAvgPool2d((1, None))
        self.cmp = nn.AdaptiveMaxPool2d((1, None))
        self.ca_conv = nn.Sequential(CBR(out_channels, out_channels, 1), CBR(out_channels, out_channels, 1))
        self.ja_conv = CBR(out_channels * 2, out_channels, kernel_size=1)
        self.sc_conv = CBR(out_channels, out_channels, kernel_size=1)
        self.predictor = nn.Conv2d(out_channels, 1, kernel_size=1, bias=True)

    def forward(self, fca_cur: torch.Tensor, fcc_prev: torch.Tensor):
        target_size = fca_cur.shape[-2:]
        if fcc_prev.shape[-2:] != target_size:
            fcc_prev = F.interpolate(fcc_prev, size=target_size, mode="bilinear", align_corners=False)
        a_n = self.agg(torch.cat([fca_cur, fcc_prev], dim=1))
        ga_n = self.ga_conv((self.gap(a_n) + self.gmp(a_n)) * a_n)
        ca_n = self.ca_conv(self.cap(a_n) + self.cmp(a_n)).expand_as(ga_n)
        ja_n = self.ja_conv(torch.cat([ca_n, ga_n], dim=1))

        h, w = target_size
        pooled_size = (max(1, h // self.pool_ratio), max(1, w // self.pool_ratio))
        sc = F.interpolate(
            self.sc_conv(F.adaptive_avg_pool2d(a_n, output_size=pooled_size)),
            size=target_size,
            mode="bilinear",
            align_corners=False,
        )
        f_sc = a_n + torch.sigmoid(sc)
        fcc_n = ja_n * f_sc + a_n
        p_n = self.predictor(fcc_n)
        return fcc_n, p_n
