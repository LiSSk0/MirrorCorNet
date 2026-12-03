# Код авторов PMDNet

Источник: [официальная страница Progressive Mirror Detection](https://jiaying.link/cvpr2020-pgd/),
архив [pmd_release.zip](https://jiaying.link/cvpr2020-pgd/pmd_release.zip), скачан 27 ноября 2026.
Лицензия из архива сохранена без изменений в LICENSE.txt.

Включены `model/pmd.py`, `backbone/resnext/resnext101_regular.py`
и `backbone/resnext/resnext_101_32x4d_.py`. Файлы собраны в один Python-пакет.

Изменения:

- Импорты сделаны относительными внутри пакета.
- В INF вместо жёсткого `.cuda()` используются устройство и тип входного тензора,
  чтобы одна архитектура работала на CPU и CUDA.
- Устаревшее `F.upsample` заменено эквивалентным `F.interpolate`, параметры сохранены.

Архитектура, имена обучаемых параметров и sigmoid на выходе сохранены.
Наш скрипт берёт последний выход `final`, не применяя sigmoid второй раз.
Отдельные ImageNet-веса для backbone и загрузка из интернета при запуске не нужны.

SHA256 исходного архива:
`e4cf1054e20ab5ab760241b913500646e870bce5e68b545a483c67d1de9b739b`.

```bibtex
@inproceedings{PMD:2020,
  author={Jiaying Lin and Guodong Wang and Rynson W.H. Lau},
  title={Progressive Mirror Detection},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  year={2020}
}
```
