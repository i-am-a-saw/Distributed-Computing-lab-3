#include <mpi.h> // Подключаем интерфейс MPI для распределённых вычислений
#include <algorithm> // Подключаем алгоритмы стандартной библиотеки
#include <cmath> // Подключаем математические функции
#include <cstdlib> // Подключаем стандартные функции общего назначения
#include <fstream> // Подключаем работу с файлами
#include <iomanip> // Подключаем форматирование потокового вывода
#include <iostream> // Подключаем стандартный ввод и вывод
#include <numeric> // Подключаем числовые алгоритмы стандартной библиотеки
#include <sstream> // Подключаем строковый поток для разбора аргументов
#include <string> // Подключаем тип string
#include <vector> // Подключаем динамические массивы vector

static void partition(int n, int p, std::vector<int>& counts, std::vector<int>& displs) { // Функция распределяет n элементов между p процессами
    counts.resize(p); displs.resize(p); // Выделяем массивы количества элементов и смещений для каждого процесса
    int base = n / p, rem = n % p, off = 0; // Вычисляем базовое число элементов, остаток и начальное смещение
    for (int r = 0; r < p; ++r) { counts[r] = base + (r < rem); displs[r] = off; off += counts[r]; } // Распределяем остаток по первым процессам и рассчитываем смещения
}

static double sequential(const std::vector<double>& A, const std::vector<double>& x, // Последовательная функция умножения матрицы на вектор
                         std::vector<double>& y, int n) {
    double t0 = MPI_Wtime(); // Запоминаем момент начала последовательного вычисления
    y.assign(n, 0.0); // Создаём выходной вектор длины n и заполняем его нулями
    for (int i = 0; i < n; ++i) // Перебираем строки матрицы
        for (int j = 0; j < n; ++j) y[i] += A[(size_t)i*n+j] * x[j]; // Вычисляем скалярное произведение строки матрицы и вектора
    return MPI_Wtime() - t0; // Возвращаем затраченное последовательным алгоритмом время
}

// Разбиение по строкам - каждый процесс получает набор целых строк матрицы.
static double row_method(const std::vector<double>& A, const std::vector<double>& x, // Объявляем параллельный алгоритм с разбиением по строкам
                         std::vector<double>& y, int n, int rank, int p) { // Продолжение параметров - размер, номер процесса и число процессов
    std::vector<int> rc, rd; partition(n, p, rc, rd); // Рассчитываем число строк и смещения для каждого процесса
    std::vector<int> ac(p), ad(p); // Создаём массивы количества элементов матрицы и смещений в элементах
    for (int r=0; r<p; ++r) { ac[r]=rc[r]*n; ad[r]=rd[r]*n; } // Переводим число строк и смещения в количество элементов матрицы
    int local_rows=rc[rank]; // Определяем число строк, назначенных текущему процессу
    std::vector<double> localA((size_t)local_rows*n), localY(local_rows), xv(n); // Выделяем локальную часть матрицы, локальный результат и копию вектора
    if (rank==0) xv=x; // Нулевой процесс копирует исходный вектор в буфер рассылки
    MPI_Barrier(MPI_COMM_WORLD); double t0=MPI_Wtime(); // Синхронизируем процессы и начинаем измерение времени
    MPI_Scatterv(rank==0?A.data():nullptr, ac.data(), ad.data(), MPI_DOUBLE, // Начинаем рассылку частей матрицы, данные отправляет нулевой процесс
                 localA.data(), local_rows*n, MPI_DOUBLE, 0, MPI_COMM_WORLD); // Каждый процесс получает свои строки матрицы
    MPI_Bcast(xv.data(), n, MPI_DOUBLE, 0, MPI_COMM_WORLD); // Рассылаем полный вектор всем процессам
    for (int i=0;i<local_rows;++i) { // Перебираем строки локальной части матрицы
        double s=0; for (int j=0;j<n;++j) s += localA[(size_t)i*n+j]*xv[j]; // Считаем скалярное произведение текущей локальной строки и вектора
        localY[i]=s; // Сохраняем вычисленную сумму в локальный выходной вектор
    }
    if (rank==0) y.resize(n); // На нулевом процессе выделяем память под полный результирующий вектор
    MPI_Gatherv(localY.data(), local_rows, MPI_DOUBLE, rank==0?y.data():nullptr, // Собираем локальные результаты на нулевом процессе
                rc.data(), rd.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD); // Передаём параметры размещения частей и завершаем коллективную операцию
    double elapsed=MPI_Wtime()-t0, max_elapsed=0; // Вычисляем локальное время и подготавливаем переменную максимального времени
    MPI_Reduce(&elapsed,&max_elapsed,1,MPI_DOUBLE,MPI_MAX,0,MPI_COMM_WORLD); // Находим максимальное время среди процессов, чтобы учесть самый медленный
    return max_elapsed; // Возвращаем максимальное время выполнения параллельного алгоритма
} 

// Разбиение по столбцам - процесс получает столбцы матрицы и соответствующие элементы вектора
static double column_method(const std::vector<double>& A, const std::vector<double>& x, // Объявляем параллельный алгоритм с разбиением по столбцам
                            std::vector<double>& y, int n, int rank, int p) {
    std::vector<int> cc, cd; partition(n,p,cc,cd); // Распределяем столбцы матрицы между процессами
    std::vector<int> counts(p), displs(p); int offset=0; // Создаём массивы размеров и смещений и инициализируем смещение
    for(int r=0;r<p;++r){ counts[r]=n*cc[r]; displs[r]=offset; offset+=counts[r]; } // Рассчитываем объём и смещение упакованного блока столбцов каждого процесса
    std::vector<double> packed; // Объявляем буфер для матрицы, переставленной в удобный для рассылки порядок
    if(rank==0){ packed.resize((size_t)n*n); for(int r=0;r<p;++r) for(int i=0;i<n;++i) // Только нулевой процесс формирует упакованную матрицу
        for(int j=0;j<cc[r];++j) packed[(size_t)displs[r]+(size_t)i*cc[r]+j]=A[(size_t)i*n+cd[r]+j]; } // Перекладываем столбцы каждого процесса в непрерывный участок буфера
    std::vector<double> localA((size_t)n*cc[rank]), localX(cc[rank]), partial(n,0.0); // Выделяем локальные столбцы матрицы, часть вектора и частичный результат
    if(rank==0) y.resize(n); // На нулевом процессе выделяем память под итоговый вектор
    MPI_Barrier(MPI_COMM_WORLD); double t0=MPI_Wtime(); // Синхронизируем процессы и начинаем измерение времени
    MPI_Scatterv(rank==0?packed.data():nullptr,counts.data(),displs.data(),MPI_DOUBLE, // Рассылаем упакованные блоки столбцов матрицы между процессами
                 localA.data(),n*cc[rank],MPI_DOUBLE,0,MPI_COMM_WORLD); // Каждый процесс получает свой блок столбцов
    MPI_Scatterv(rank==0?x.data():nullptr,cc.data(),cd.data(),MPI_DOUBLE, // Рассылаем каждому процессу соответствующие элементы исходного вектора
                 localX.data(),cc[rank],MPI_DOUBLE,0,MPI_COMM_WORLD); // Получаем локальный фрагмент вектора
    for(int i=0;i<n;++i){ double s=0; for(int j=0;j<cc[rank];++j) s+=localA[(size_t)i*cc[rank]+j]*localX[j]; partial[i]=s; } // Вычисляем частичную сумму для каждой строки по назначенным столбцам
    MPI_Reduce(partial.data(),rank==0?y.data():nullptr,n,MPI_DOUBLE,MPI_SUM,0,MPI_COMM_WORLD); // Суммируем частичные результаты всех процессов на нулевом процессе
    double elapsed=MPI_Wtime()-t0,max_elapsed=0; // Вычисляем локальное время и подготавливаем переменную максимального времени
    MPI_Reduce(&elapsed,&max_elapsed,1,MPI_DOUBLE,MPI_MAX,0,MPI_COMM_WORLD); // Определяем максимальное время среди всех процессов
    return max_elapsed; // Возвращаем максимальное время параллельного вычисления
}

// Блочное разбиение - каждый процесс получает прямоугольный блок матрицы
// Вектор рассылается всем процессам, частичные суммы затем объединяются
static double block_method(const std::vector<double>& A, const std::vector<double>& x, // Объявляем параллельный алгоритм с двумерным блочным разбиением
                           std::vector<double>& y, int n, int rank, int p) { // Продолжение параметров функции
    int dims[2]={0,0}; MPI_Dims_create(p,2,dims); // MPI автоматически подбирает двумерную конфигурацию процессов
    int pr=dims[0], pc=dims[1], my_r=rank/pc, my_c=rank%pc; // Определяем число процессных строк и столбцов, а также координаты текущего процесса
    std::vector<int> rcounts,rdispls,ccounts,cdispls; // Объявляем массивы распределения строк и столбцов
    partition(n,pr,rcounts,rdispls); partition(n,pc,ccounts,cdispls); // Независимо распределяем строки и столбцы матрицы по измерениям сетки
    std::vector<int> counts(p),displs(p); int offset=0; // Создаём массивы размеров и смещений блоков для всех процессов
    for(int r=0;r<pr;++r) for(int c=0;c<pc;++c){ int q=r*pc+c; counts[q]=rcounts[r]*ccounts[c]; displs[q]=offset; offset+=counts[q]; } // Для каждой позиции сетки вычисляем размер блока и его смещение в буфере
    std::vector<double> packed; // Объявляем буфер для последовательного размещения всех блоков
    if(rank==0){ packed.resize((size_t)n*n); for(int r=0;r<pr;++r) for(int c=0;c<pc;++c){ // Нулевой процесс подготавливает упакованную матрицу по блокам
        int q=r*pc+c, k=displs[q]; // Определяем номер процесса в сетке и начальную позицию его блока
        for(int i=0;i<rcounts[r];++i) for(int j=0;j<ccounts[c];++j) // Перебираем строки и столбцы текущего блока
            packed[k++]=A[(size_t)(rdispls[r]+i)*n+cdispls[c]+j]; // Копируем элементы блока из исходной матрицы в упакованный буфер
    }}
    int lr=rcounts[my_r], lc=ccounts[my_c]; // Определяем количество локальных строк и столбцов текущего процесса
    std::vector<double> localA((size_t)lr*lc), xv(n), partial(n,0.0); // Выделяем память под блок матрицы, полный вектор и частичный результат
    if(rank==0) y.resize(n); // На нулевом процессе выделяем память под результирующий вектор
    MPI_Barrier(MPI_COMM_WORLD); double t0=MPI_Wtime(); // Синхронизируем процессы и начинаем измерение времени
    MPI_Scatterv(rank==0?packed.data():nullptr,counts.data(),displs.data(),MPI_DOUBLE, // Начинаем рассылку блоков матрицы от нулевого процесса
                 localA.data(),lr*lc,MPI_DOUBLE,0,MPI_COMM_WORLD); // Каждый процесс получает свой прямоугольный блок
    if(rank==0) xv=x; // Нулевой процесс копирует исходный вектор в буфер рассылки
    MPI_Bcast(xv.data(),n,MPI_DOUBLE,0,MPI_COMM_WORLD); // Рассылаем полный вектор всем процессам
    for(int i=0;i<lr;++i){ double s=0; for(int j=0;j<lc;++j) s+=localA[(size_t)i*lc+j]*xv[cdispls[my_c]+j]; // Для каждой локальной строки вычисляем вклад по локальным столбцам
        partial[rdispls[my_r]+i]=s; } // Записываем частичную сумму в позицию глобальной строки
    MPI_Reduce(partial.data(),rank==0?y.data():nullptr,n,MPI_DOUBLE,MPI_SUM,0,MPI_COMM_WORLD); // Суммируем частичные векторы всех процессов на нулевом процессе
    double elapsed=MPI_Wtime()-t0,max_elapsed=0; // Вычисляем локальное время и подготавливаем максимальное время
    MPI_Reduce(&elapsed,&max_elapsed,1,MPI_DOUBLE,MPI_MAX,0,MPI_COMM_WORLD); // Находим максимальное время выполнения среди процессов
    return max_elapsed; // Возвращаем максимальное время параллельного алгоритма
}

static bool check(const std::vector<double>& a,const std::vector<double>& b){ // Функция сравнивает два вектора с допустимой относительной погрешностью
    if(a.size()!=b.size()) return false; // Если размеры векторов различаются, результаты заведомо не совпадают
    for(size_t i=0;i<a.size();++i) if(std::abs(a[i]-b[i])>1e-8*std::max(1.0,std::abs(a[i]))) return false; // Проверяем каждый элемент с учётом допуска 1e-8
    return true; // Если все элементы прошли проверку, векторы считаются совпадающими
}

int main(int argc,char** argv){ // Точка входа в программу, аргументы командной строки передаются в MPI
    MPI_Init(&argc,&argv); int rank,p; MPI_Comm_rank(MPI_COMM_WORLD,&rank); MPI_Comm_size(MPI_COMM_WORLD,&p); // Инициализируем MPI и получаем номер текущего процесса и общее число процессов
    std::vector<int> sizes={256,512,1024,2048}; int repeats=5; std::string out="results.csv"; // Задаём размеры матриц по умолчанию, число повторов и имя CSV-файла
    for(int i=1;i<argc;++i){ std::string a=argv[i]; // Перебираем аргументы командной строки
        if(a=="--sizes" && i+1<argc){ sizes.clear(); std::stringstream ss(argv[++i]); std::string v; while(std::getline(ss,v,',')) sizes.push_back(std::stoi(v)); } // Разбираем список размеров матриц, переданный через --sizes
        else if(a=="--repeats" && i+1<argc) repeats=std::max(1,std::stoi(argv[++i])); // Разбираем число повторов и гарантируем минимум один повтор
        else if(a=="--output" && i+1<argc) out=argv[++i]; // Разбираем путь выходного CSV-файла
    }
    std::ofstream csv; if(rank==0){ csv.open(out); csv<<"algorithm,n,processes,parallel_time,seq_time,speedup,efficiency,verified\n"; csv<<std::setprecision(10); } // Создаём CSV на нулевом процессе, записываем заголовок и точность чисел
    for(int n:sizes){ // Последовательно проводим эксперименты для каждого размера матрицы
        std::vector<double>A,x,ref,y; double seq=0; // Объявляем исходные матрицу и вектор, эталонный и текущий результаты
        if(rank==0){ A.resize((size_t)n*n); x.resize(n); for(int i=0;i<n;++i){ x[i]=1.0+(i%7)*0.1; for(int j=0;j<n;++j) A[(size_t)i*n+j]=((i*17+j*13)%101)/101.0; } // На нулевом процессе заполняем тестовые данные воспроизводимыми значениями
            seq=sequential(A,x,ref,n); } // Вычисляем эталонный результат последовательным алгоритмом
        MPI_Bcast(&seq,1,MPI_DOUBLE,0,MPI_COMM_WORLD); // Передаём время последовательного вычисления всем процессам
        struct Method{const char* name; double(*fn)(const std::vector<double>&,const std::vector<double>&,std::vector<double>&,int,int,int);}; // Описываем тип структуры, хранящей имя и указатель на функцию алгоритма
        Method methods[]={{"rows",row_method},{"columns",column_method},{"blocks",block_method}}; // Формируем список трёх реализованных способов разбиения
        for(auto&m:methods){ double total=0; bool ok=true; // Последовательно запускаем каждый алгоритм и инициализируем накопители
            for(int rep=-1;rep<repeats;++rep){ double t=m.fn(A,x,y,n,rank,p); if(rep>=0) total+=t; if(rank==0 && !check(ref,y)) ok=false; } // Выполняем один прогревочный запуск и заданное число измерений, проверяем результат
            if(rank==0){ double avg=total/repeats, speed=seq/avg, eff=speed/p; // На нулевом процессе вычисляем среднее время, ускорение и эффективность
                csv<<m.name<<','<<n<<','<<p<<','<<avg<<','<<seq<<','<<speed<<','<<eff<<','<<(ok?"true":"false")<<'\n'; csv.flush(); // Записываем строку результатов в CSV и сбрасываем буфер файла
                std::cout<<"N="<<n<<" P="<<p<<" "<<m.name<<" time="<<avg<<" s speedup="<<speed<<" verified="<<(ok?"yes":"NO")<<'\n'; } // Выводим краткую информацию о результате эксперимента в консоль
        }
    }
    if (rank == 0) {
        csv.close(); // Закрываем CSV-файл на нулевом процессе
    }
    MPI_Finalize(); // Завершаем работу MPI
    return 0;
}
