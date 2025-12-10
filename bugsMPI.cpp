#include "mpi.h"
#include <iostream>
#include <vector>
#include <fstream>
#include <cstdint>
#include <limits>
#include <string>

bool read_capacity(const std::string& path, int& capacity) {
    std::ifstream in(path);
    if (!in) return false;
    in >> capacity;
    return true;
}

bool read_vector(const std::string& path, std::vector<int>& v) {
    std::ifstream in(path);
    if (!in) return false;
    v.clear();
    int x;
    while (in >> x) {
        v.push_back(x);
    }
    return !v.empty();
}

int main(int argc, char* argv[]) {
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (argc < 3) {
        if (rank == 0) {
            std::cerr << "Usage: mpiexec -n <P> " << argv[0]
                << " <folder_path> <problem_id>\n";
            std::cerr << "Example: mpiexec -n 4 " << argv[0]
                << " C:\\data\\knapsack_01 p01\n";
        }
        MPI_Finalize();
        return 1;
    }

    std::string folder = argv[1];   // путь к папке
    std::string pid = argv[2];   // p01, p02, ...

    // Добавим завершающий слэш, если нужно
    if (!folder.empty()) {
        char last = folder.back();
        if (last != '\\' && last != '/')
            folder += "\\";
    }

    // Полные пути к файлам
    std::string file_c = folder + pid + "_c.txt";
    std::string file_w = folder + pid + "_w.txt";
    std::string file_p = folder + pid + "_p.txt";
    std::string file_res = folder + pid + "_res.txt"; // наш результат

    int capacity = 0;
    std::vector<int> weight, profit;

    if (rank == 0) {
        std::cout << "[Rank 0] folder = " << folder << ", problem = " << pid << std::endl;

        if (!read_capacity(file_c, capacity)) {
            std::cerr << "[Rank 0] Cannot read capacity from " << file_c << std::endl;
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        if (!read_vector(file_w, weight)) {
            std::cerr << "[Rank 0] Cannot read weights from " << file_w << std::endl;
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        if (!read_vector(file_p, profit)) {
            std::cerr << "[Rank 0] Cannot read profits from " << file_p << std::endl;
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        if (weight.size() != profit.size()) {
            std::cerr << "[Rank 0] weight.size() != profit.size()" << std::endl;
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        std::cout << "[Rank 0] n = " << weight.size()
            << ", capacity = " << capacity << std::endl;
    }

    double t_start = MPI_Wtime();
    int n = 0;
    if (rank == 0) n = (int)weight.size();

    // Рассылаем n и capacity
    MPI_Bcast(&n, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&capacity, 1, MPI_INT, 0, MPI_COMM_WORLD);

    if (rank != 0) {
        weight.resize(n);
        profit.resize(n);
    }

    // Рассылаем веса и профиты
    MPI_Bcast(weight.data(), n, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(profit.data(), n, MPI_INT, 0, MPI_COMM_WORLD);

    // Ограничение по n (для маски)
    if (n > 63) {
        if (rank == 0) {
            std::cerr << "Error: n > 63, too many items for bitmask enumeration.\n";
        }
        MPI_Finalize();
        return 1;
    }

    uint64_t total_subsets = (n == 64)
        ? std::numeric_limits<uint64_t>::max()
        : (1ULL << n);

    int      local_best_profit = 0;
    int      local_best_weight = 0;
    uint64_t local_best_mask = 0;

    for (uint64_t mask = rank; mask < total_subsets; mask += size) {
        int sum_w = 0;
        int sum_p = 0;

        for (int i = 0; i < n; ++i) {
            if (mask & (1ULL << i)) {
                sum_w += weight[i];
                if (sum_w > capacity) {
                    sum_p = -1;
                    break;
                }
                sum_p += profit[i];
            }
        }

        if (sum_p >= 0 && sum_p > local_best_profit) {
            local_best_profit = sum_p;
            local_best_weight = sum_w;
            local_best_mask = mask;
        }
    }

    // Собираем все локальные best на rank 0
    if (rank == 0) {
        std::vector<int>      all_profit(size);
        std::vector<uint64_t> all_mask(size);
        std::vector<int>      all_weight(size);

        MPI_Gather(&local_best_profit, 1, MPI_INT,
            all_profit.data(), 1, MPI_INT,
            0, MPI_COMM_WORLD);
        MPI_Gather(&local_best_mask, 1, MPI_UNSIGNED_LONG_LONG,
            all_mask.data(), 1, MPI_UNSIGNED_LONG_LONG,
            0, MPI_COMM_WORLD);
        MPI_Gather(&local_best_weight, 1, MPI_INT,
            all_weight.data(), 1, MPI_INT,
            0, MPI_COMM_WORLD);

        // Ищем глобальный максимум прибыли и его маску/вес
        int      best_profit = all_profit[0];
        uint64_t best_mask = all_mask[0];
        int      best_weight = all_weight[0];

        for (int r = 1; r < size; ++r) {
            if (all_profit[r] > best_profit) {
                best_profit = all_profit[r];
                best_mask = all_mask[r];
                best_weight = all_weight[r];
            }
        }

        std::cout << "[Rank 0] Best profit = " << best_profit
            << ", best weight = " << best_weight << std::endl;

        double t_end = MPI_Wtime();
        double elapsed = t_end - t_start;
        std::cout << "Elapsed time: " << elapsed << " seconds" << std::endl;

        // Восстанавливаем вектор 0/1
        std::vector<int> sol(n, 0);
        for (int i = 0; i < n; ++i) {
            if (best_mask & (1ULL << i)) sol[i] = 1;
        }

        std::ofstream out(file_res);
        if (!out) {
            std::cerr << "[Rank 0] Cannot open " << file_res << " for writing\n";
        }
        else {
            for (int i = 0; i < n; ++i) {
                out << sol[i] << "\n";
            }
            std::cout << "[Rank 0] Result written to " << file_res << std::endl;
        }
    } else {
        MPI_Gather(&local_best_profit, 1, MPI_INT,
            nullptr, 0, MPI_INT,
            0, MPI_COMM_WORLD);
        MPI_Gather(&local_best_mask, 1, MPI_UNSIGNED_LONG_LONG,
            nullptr, 0, MPI_UNSIGNED_LONG_LONG,
            0, MPI_COMM_WORLD);
        MPI_Gather(&local_best_weight, 1, MPI_INT,
            nullptr, 0, MPI_INT,
            0, MPI_COMM_WORLD);
    }

    MPI_Finalize();
    return 0;
}