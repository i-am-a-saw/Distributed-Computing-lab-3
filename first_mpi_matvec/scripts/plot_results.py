#!/usr/bin/env python3  # Запускаем скрипт через интерпретатор Python 3
import argparse  # Подключаем разбор аргументов командной строки
import os  # Подключаем функции работы с файловой системой
import pandas as pd  # Подключаем pandas для чтения и обработки таблиц CSV
import matplotlib.pyplot as plt  # Подключаем matplotlib для построения графиков


def main():  # Определяем главную функцию построения графиков
    ap = argparse.ArgumentParser()  # Создаём парсер аргументов командной строки
    ap.add_argument("csv", nargs="?", default="results.csv")  # Добавляем необязательный путь к CSV с результатами
    ap.add_argument("--out", default="plots")  # Добавляем каталог, в который будут сохранены графики
    args = ap.parse_args()  # Разбираем переданные пользователем аргументы
    df = pd.read_csv(args.csv)  # Загружаем результаты экспериментов из CSV-файла
    os.makedirs(args.out, exist_ok=True)  # Создаём каталог для графиков, если он ещё не существует
    for metric, title, ylabel in [  # Перебираем три метрики, для каждой задаём заголовок и подпись оси Y
        ("parallel_time", "MPI matrix-vector multiplication: execution time", "Time, seconds"),  # Настраиваем график времени параллельного выполнения
        ("speedup", "MPI matrix-vector multiplication: speedup", "Speedup"),  # Настраиваем график ускорения
        ("efficiency", "MPI matrix-vector multiplication: efficiency", "Efficiency"),  # Настраиваем график эффективности
    ]:
        fig, ax = plt.subplots(figsize=(9, 5.5))  # Создаём отдельную фигуру и область построения графика
        for (algorithm, processes), group in df.groupby(["algorithm", "processes"]):  # Группируем строки таблицы по алгоритму и числу процессов
            group = group.sort_values("n")  # Сортируем точки каждой группы по размеру матрицы
            ax.plot(group["n"], group[metric], marker="o", label=f"{algorithm}, P={processes}")  # Строим линию для группы и добавляем её подпись в легенду
        ax.set_title(title); ax.set_xlabel("Matrix size N (N × N)"); ax.set_ylabel(ylabel)  # Устанавливаем заголовок графика и подписи осей
        ax.grid(True, alpha=0.3); ax.legend(); fig.tight_layout()  # Включаем сетку, легенду и автоматически подбираем отступы
        fig.savefig(os.path.join(args.out, metric + ".png"), dpi=160); plt.close(fig)  # Сохраняем график в PNG и закрываем фигуру для освобождения памяти

if __name__ == "__main__": main()  # Запускаем главную функцию только при непосредственном запуске этого файла
