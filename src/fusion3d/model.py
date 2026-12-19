"""CNN доповнення глибини: LiDAR-backbone та уточнення за RGB.

Входи: RGB [B,3,H,W] у масштабі 0–1, розріджена глибина вздовж осі Z
камери [B,1,H,W], поділена на 80 м, та бінарна маска її вимірів.
Вихід: щільна глибина в тому самому нормуванні. H і W мають бути кратними 8."""

import torch
from torch import nn
from torch.nn import functional as F


def conv_block(inputs, outputs):
    """Створити дві згортки 3×3 з ReLU без зміни просторового розміру.

    Аргументи inputs і outputs задають кількість вхідних та вихідних каналів.
    Повертає nn.Sequential; padding=1 зберігає висоту й ширину ознак.
    """
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(outputs, outputs, 3, padding=1),
        nn.ReLU(),
    )


def upsample_and_join(features, skip):
    """Збільшити карту ознак до розміру skip і об'єднати їх за каналами.

    features і skip мають форму [B,C,H,W] з однаковим B. Білінійна
    інтерполяція узгоджує H,W, а конкатенація додає кількості каналів.
    Саме тому декодер приймає, наприклад, 128+64=192 канали.
    """
    features = F.interpolate(features, size=skip.shape[-2:], mode="bilinear", align_corners=False)
    return torch.cat((features, skip), dim=1)


def patches(value, kernel, padding_mode="replicate"):
    """Зібрати околи кожного пікселя без зміни їхнього розташування.

    Для value [B,C,H,W] і непарного kernel повертає [B,C,kernel²,H,W].
    replicate повторює край зображення; constant доповнює його нулями.
    Останній режим потрібен, щоб за межею кадру не з'являлися виміри LiDAR.
    """
    padded = F.pad(value, (kernel // 2,) * 4, mode=padding_mode)
    return F.unfold(padded, kernel).reshape(*value.shape[:2], kernel * kernel, *value.shape[-2:])


class DepthBackbone(nn.Module):
    """Кодувальник і декодер початкової глибини за LiDAR та маскою вимірів."""

    def __init__(self):
        """Побудувати чотири рівні кодування та три рівні декодування.

        Окремі згортки 1×1 готують skip-зв'язки; наступний рівень кодувальника
        отримує ознаки до цієї проєкції. Вихідна згортка формує один канал.
        """
        super().__init__()
        self.encoder = nn.ModuleList(
            (
                conv_block(2, 16),
                conv_block(16, 32),
                conv_block(32, 64),
                conv_block(64, 128),
            )
        )
        self.projections = nn.ModuleList(
            nn.Sequential(nn.Conv2d(width, width, 1), nn.ReLU()) for width in (16, 32, 64, 128)
        )
        self.decoder = nn.ModuleList((conv_block(192, 64), conv_block(96, 32), conv_block(48, 16)))
        self.head = nn.Conv2d(16, 1, 1)

    def forward(self, sparse, mask):
        """Оцінити початкову щільну глибину без RGB.

        sparse і mask: [B,1,H,W], глибина нормована діленням на 80 м.
        Після трьох зменшень удвічі декодер відновлює розмір через skip-зв'язки.
        Повертає [B,1,H,W] у тому самому масштабі; softplus забезпечує додатність.
        """
        features = torch.cat((sparse, mask), dim=1)
        skips = []
        for level, (encoder, projection) in enumerate(
            zip(self.encoder, self.projections, strict=True)
        ):
            if level:
                features = F.max_pool2d(features, 2)
            features = encoder(features)
            skips.append(projection(features))
        features = skips[-1]
        for decoder, skip in zip(self.decoder, reversed(skips[:-1]), strict=True):
            features = decoder(upsample_and_join(features, skip))
        return F.softplus(self.head(features))


class DepthCompletion(nn.Module):
    """Уточнення початкової глибини за RGB, сусідніми глибинами та вимірами LiDAR."""

    def __init__(self, *, train_backbone=True):
        """Побудувати backbone, RGB-коректор і вихідні голови уточнення.

        train_backbone=False заморожує параметри початкової оцінки глибини.
        Коректор має шість входів: три RGB-канали, початкову й розріджену
        глибини та маску. Голови задають поправку, ваги околів 3×3 і 5×5
        та силу їх застосування. Нульова ініціалізація поправок зберігає
        початкову функцію backbone до завантаження або навчання ваг.
        """
        super().__init__()
        self.train_backbone = train_backbone
        self.backbone = DepthBackbone().requires_grad_(train_backbone)
        self.encoder0 = conv_block(6, 16)
        self.encoder1 = conv_block(16, 32)
        self.bottleneck = conv_block(32, 64)
        self.decoder1 = conv_block(96, 32)
        self.decoder0 = conv_block(48, 16)
        self.residual = nn.Conv2d(16, 1, 1)
        self.local_logits = nn.Conv2d(16, 9, 1)
        self.local_gate = nn.Conv2d(16, 1, 1)
        self.sparse_logits = nn.Conv2d(16, 25, 1)
        self.sparse_gate = nn.Conv2d(16, 1, 1)
        self.color_strength = nn.Parameter(torch.zeros(()))
        self.sparse_color_strength = nn.Parameter(torch.zeros(()))
        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
                nn.init.zeros_(layer.bias)
        nn.init.xavier_normal_(self.backbone.head.weight)
        nn.init.constant_(self.backbone.head.bias, -1.5)
        for head in (self.residual, self.local_gate, self.sparse_gate):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, image, sparse, mask):
        """Обчислити щільну глибину за суміщеними RGB та LiDAR.

        Аргументи:
            image: RGB [B,3,H,W], значення від 0 до 1.
            sparse: глибина вздовж осі Z камери [B,1,H,W], поділена на 80 м.
            mask: маска вимірів тієї самої форми; 1 у виміряних пікселях.

        Повертає невід'ємну карту [B,1,H,W], також поділену на 80 м.
        H і W мають бути кратними 8; несумісні форми спричиняють ValueError.

        Спочатку backbone відновлює глибину, потім коректор використовує RGB
        для залишкової поправки та локального усереднення. Окіл 3×3 уточнює
        початкову карту, окіл 5×5 залучає лише наявні виміри LiDAR.
        Маскування й повторне нормування ваг вимикають вимірювальну поправку
        в порожніх околах. Обмежені tanh-поправки задаються в масштабі 2 м.
        """
        if sparse.ndim != 4 or sparse.shape[1] != 1 or sparse.shape != mask.shape:
            raise ValueError("Depth and mask must be matching [B,1,H,W] tensors")
        if any(size % 8 for size in sparse.shape[-2:]):
            raise ValueError("H and W must be divisible by 8")
        if image.shape != (sparse.shape[0], 3, *sparse.shape[-2:]):
            raise ValueError("RGB must match depth as [B,3,H,W]")

        initial = self.backbone(sparse, mask)
        skip0 = self.encoder0(torch.cat((image, initial, sparse, mask), dim=1))
        skip1 = self.encoder1(F.max_pool2d(skip0, 2))
        features = self.bottleneck(F.max_pool2d(skip1, 2))
        features = self.decoder1(upsample_and_join(features, skip1))
        features = self.decoder0(upsample_and_join(features, skip0))

        # Поправки нормовані як глибина: 2/80 відповідає межі 2 м.
        bound = 2.0 / 80.0
        prediction = initial + bound * torch.tanh(self.residual(features))
        color_distance = (patches(image, 3) - image.unsqueeze(2)).square().mean(dim=1)
        color_distance = (color_distance / 0.01).clamp_max(20)
        logits = self.local_logits(features) - 2 * self.color_strength.tanh() * color_distance
        local = (logits.softmax(dim=1) * patches(initial, 3).squeeze(1)).sum(dim=1, keepdim=True)
        prediction = (prediction + self.local_gate(features).tanh() * (local - initial)).clamp_min(
            0
        )

        color_distance = (patches(image, 5) - image.unsqueeze(2)).square().mean(dim=1)
        color_distance = (color_distance / 0.01).clamp_max(20)
        logits = (
            self.sparse_logits(features) - 2 * self.sparse_color_strength.tanh() * color_distance
        )
        valid = patches(mask, 5, "constant").squeeze(1) > 0
        weights = logits.masked_fill(~valid, -1e4).softmax(dim=1) * valid
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-8)
        measured = (weights * patches(sparse, 5, "constant").squeeze(1)).sum(dim=1, keepdim=True)
        correction = bound * torch.tanh((measured - prediction) / bound)
        correction = correction * valid.any(dim=1, keepdim=True)
        return (prediction + self.sparse_gate(features).tanh() * correction).clamp_min(0)
