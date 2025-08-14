// ────────────────────────────────────────────────────────────────
// matrix.hpp  ── 宣告 (C++11/14 相容)
// ────────────────────────────────────────────────────────────────
#ifndef MATRIX_HPP
#define MATRIX_HPP

#include <Eigen/Dense>
#include <opencv2/opencv.hpp>
#include <nlohmann/json.hpp>
#include <vector>
#include <initializer_list>
#include <ostream>

// 方便在外部重用，維持與舊版一致
using MatrixXfRM = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

class Matrix {
private:
    MatrixXfRM data;           // 主要儲存容器

public:
    /* ──────── 建構與工廠 ──────── */
    Matrix();                                           // 空矩陣 (0×0)
    Matrix(int r, int c);                               // 固定尺寸
    explicit Matrix(const MatrixXfRM& eigenMat);        // 由 Eigen 來
    explicit Matrix(const cv::Mat& mat);                // 由 cv::Mat 來
    Matrix(int r, int c, const float* values);          // 由裸指標
    Matrix(int r, int c, std::initializer_list<float> values); // 由 init‑list
    Matrix(int r, int c, const std::vector<float>& values);     // 由 flat vector
    explicit Matrix(const std::vector<std::vector<float>>& vec);// 嵌套 vector

    static Matrix eye(int size);                        // 單位矩陣

    /* ──────── 運算子 ──────── */
    Matrix  operator+(const Matrix& other) const;
    Matrix  operator-(const Matrix& other) const;
    Matrix  operator*(const Matrix& other) const;       // element‑wise
    Matrix  matmul(const Matrix& other)  const;         // 真正矩陣乘
    Matrix  operator*(float scalar)      const;
    Matrix  operator/(float scalar)      const;
    Matrix  operator+(float scalar)      const;
    Matrix  operator-(float scalar)      const;

    /* ──────── 基本方法 ──────── */
    Matrix  transpose()                  const;
    Matrix  reshape(int new_r,int new_c) const;
    Matrix  inverse()                    const;
    Matrix  cross(const Matrix& v)       const;
    Matrix  block(int sr,int sc,int nr,int nc) const;
    Matrix  replicate(int rf,int cf)     const;
    float   maxCoeff()                   const;
    float   minCoeff()                   const;
    float   sum()                        const;
    Matrix  softmax()                    const;
    Matrix  normalize()                  const;
    static Matrix stack (const std::vector<Matrix>& list); // 水平拼接
    static Matrix vstack(const std::vector<Matrix>& list); // 垂直拼接
    Matrix  round()                      const;
    Matrix  meanColumnWise()             const;

    /* ──────── 行列存取 ──────── */
    Matrix               row(int idx)         const;
    std::vector<float>   row_data(int idx)    const;
    Matrix               col(int idx)         const;
    void                 setCol(int idx,const Matrix& v);
    void                 setRow(int idx,const Matrix& v);

    /* ──────── 轉換 ──────── */
    MatrixXfRM&              toEigen();
    const MatrixXfRM&        toEigen() const;
    cv::Mat                  toCvMat() const;
    std::vector<std::vector<float>> toVector() const;
    nlohmann::json           toJson() const;

    /* ──────── 元素存取 ──────── */
    float&       operator()(int r,int c);
    const float& operator()(int r,int c) const;
    int          getRows() const;
    int          getCols() const;

    /* ──────── 輸出 ──────── */
    friend std::ostream& operator<<(std::ostream& os,const Matrix& m);
};

#endif // MATRIX_HPP