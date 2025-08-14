#include "matrix.hpp"
#include <cstring>    // for memcpy
#include <stdexcept>
#include <algorithm>

/* ──────── 建構與工廠 ──────── */
Matrix::Matrix() : data(0,0) {}

Matrix::Matrix(int r,int c) : data(r,c) {}

Matrix::Matrix(const MatrixXfRM& eigenMat) : data(eigenMat) {}

Matrix::Matrix(const cv::Mat& mat)
{
    cv::Mat floatMat;
    mat.convertTo(floatMat,CV_32F);
    data = Eigen::Map<MatrixXfRM>(floatMat.ptr<float>(),mat.rows,mat.cols);
}

Matrix::Matrix(int r,int c,const float* values) : data(r,c)
{
    std::memcpy(data.data(),values,r*c*sizeof(float));
}

Matrix::Matrix(int r,int c,std::initializer_list<float> values) : data(r,c)
{
    if(static_cast<int>(values.size())!=r*c)
        throw std::runtime_error("Initializer list size mismatch");
    auto it=values.begin();
    for(int i=0;i<r;++i)
        for(int j=0;j<c;++j)
            data(i,j)=*it++;
}

Matrix::Matrix(int r,int c,const std::vector<float>& values) : data(r,c)
{
    if(static_cast<int>(values.size())!=r*c)
        throw std::runtime_error("Matrix: Incorrect number of elements");
    std::copy(values.begin(),values.end(),data.data());
}

Matrix::Matrix(const std::vector<std::vector<float>>& vec)
{
    int rows=static_cast<int>(vec.size());
    int cols=rows?static_cast<int>(vec[0].size()):0;
    data=MatrixXfRM(rows,cols);
    for(int i=0;i<rows;++i)
        for(int j=0;j<cols;++j)
            data(i,j)=vec[i][j];
}

Matrix Matrix::eye(int size)
{
    Matrix m(size,size);
    m.data.setIdentity();
    return m;
}

/* ──────── 運算子 ──────── */
Matrix Matrix::operator+(const Matrix& o) const { return Matrix(data+o.data);} 
Matrix Matrix::operator-(const Matrix& o) const { return Matrix(data-o.data);} 
Matrix Matrix::operator*(const Matrix& o) const { return Matrix(data.array()*o.data.array());}
Matrix Matrix::matmul(const Matrix& o)  const { return Matrix(data*o.data);} 
Matrix Matrix::operator*(float s) const { return Matrix(data*s);} 
Matrix Matrix::operator/(float s) const { return Matrix(data/s);} 
Matrix Matrix::operator+(float s) const { Matrix r(*this); r.data.array()+=s; return r;} 
Matrix Matrix::operator-(float s) const { Matrix r(*this); r.data.array()-=s; return r;} 

/* ──────── 其他方法 ──────── */
Matrix Matrix::transpose() const { return Matrix(data.transpose()); }

Matrix Matrix::reshape(int nr,int nc) const {
    if(nr*nc!=data.size())
        throw std::runtime_error("Reshape: element count mismatch");
    return Matrix(Eigen::Map<const MatrixXfRM>(data.data(),nr,nc));
}

Matrix Matrix::inverse() const {
    if(data.rows()!=data.cols())
        throw std::runtime_error("Inverse: not square");
    Eigen::FullPivLU<MatrixXfRM> lu(data);
    if(!lu.isInvertible())
        throw std::runtime_error("Inverse: singular");
    return Matrix(lu.inverse());
}

Matrix Matrix::cross(const Matrix& o) const {
    if(getRows()!=3||getCols()!=1||o.getRows()!=3||o.getCols()!=1)
        throw std::runtime_error("cross() only for 3x1 vectors");
    MatrixXfRM r(3,1);
    r(0,0)=data(1,0)*o.data(2,0)-data(2,0)*o.data(1,0);
    r(1,0)=data(2,0)*o.data(0,0)-data(0,0)*o.data(2,0);
    r(2,0)=data(0,0)*o.data(1,0)-data(1,0)*o.data(0,0);
    return Matrix(r);
}

Matrix Matrix::block(int sr,int sc,int nr,int nc) const { return Matrix(data.block(sr,sc,nr,nc)); }
Matrix Matrix::replicate(int rf,int cf) const { return Matrix(data.replicate(rf,cf)); }
float  Matrix::maxCoeff() const { return data.maxCoeff(); }
float  Matrix::minCoeff() const { return data.minCoeff(); }
float  Matrix::sum()      const { return data.sum(); }

Matrix Matrix::softmax() const {
    Eigen::ArrayXXf exp=data.array().exp();
    return Matrix(exp/exp.sum());
}

Matrix Matrix::normalize() const {
    float n=data.norm();
    if(n<1e-6f)
        throw std::runtime_error("normalize(): norm too small");
    return (*this)/n;
}

Matrix Matrix::stack(const std::vector<Matrix>& ms) {
    if(ms.empty()) throw std::runtime_error("stack(): empty list");
    int rows=ms[0].getRows();
    int total_cols=0;
    for(const auto& m:ms){ if(m.getRows()!=rows) throw std::runtime_error("stack(): row mismatch"); total_cols+=m.getCols(); }
    Matrix out(rows,total_cols);
    int offset=0;
    for(const auto& m:ms){ out.data.block(0,offset,rows,m.getCols())=m.data; offset+=m.getCols(); }
    return out;
}

Matrix Matrix::vstack(const std::vector<Matrix>& ms) {
    if(ms.empty()) throw std::runtime_error("vstack(): empty list");
    int cols=ms[0].getCols();
    int total_rows=0;
    for(const auto& m:ms){ if(m.getCols()!=cols) throw std::runtime_error("vstack(): col mismatch"); total_rows+=m.getRows(); }
    Matrix out(total_rows,cols);
    int offset=0;
    for(const auto& m:ms){ out.data.block(offset,0,m.getRows(),cols)=m.data; offset+=m.getRows(); }
    return out;
}

Matrix Matrix::round() const {
    Matrix r(*this);
    r.data.array()=r.data.array().round();
    return r;
}

Matrix Matrix::meanColumnWise() const {
    if(getRows()==0) throw std::runtime_error("meanColumnWise(): no rows");
    Matrix r(1,getCols());
    for(int j=0;j<getCols();++j){
        float s=0; for(int i=0;i<getRows();++i) s+=data(i,j);
        r(0,j)=s/static_cast<float>(getRows());
    }
    return r;
}

Matrix Matrix::row(int idx) const {
    if(idx<0||idx>=getRows()) throw std::out_of_range("row(): index");
    return Matrix(data.row(idx));
}

std::vector<float> Matrix::row_data(int idx) const {
    if(idx<0||idx>=getRows()) throw std::out_of_range("row_data(): index");
    return {data.row(idx).data(),data.row(idx).data()+getCols()};
}

Matrix Matrix::col(int idx) const {
    if(idx<0||idx>=getCols()) throw std::out_of_range("col(): index");
    return Matrix(data.col(idx));
}

void Matrix::setCol(int idx,const Matrix& colM) {
    if(idx<0||idx>=getCols()||colM.getCols()!=1||colM.getRows()!=getRows())
        throw std::out_of_range("setCol(): mismatch");
    data.col(idx)=colM.data;
}

void Matrix::setRow(int idx,const Matrix& rowM) {
    if(idx<0||idx>=getRows()||rowM.getRows()!=1||rowM.getCols()!=getCols())
        throw std::out_of_range("setRow(): mismatch");
    data.row(idx)=rowM.data;
}

/* ──────── 轉換 ──────── */
MatrixXfRM& Matrix::toEigen() { return data; }
const MatrixXfRM& Matrix::toEigen() const { return data; }

cv::Mat Matrix::toCvMat() const {
    cv::Mat m(getRows(),getCols(),CV_32FC1);
    Eigen::Map<Eigen::Matrix<float,Eigen::Dynamic,Eigen::Dynamic,Eigen::RowMajor>>(m.ptr<float>(),getRows(),getCols())=data;
    return m;
}

std::vector<std::vector<float>> Matrix::toVector() const {
    std::vector<std::vector<float>> v(getRows(),std::vector<float>(getCols()));
    for(int i=0;i<getRows();++i)
        for(int j=0;j<getCols();++j)
            v[i][j]=data(i,j);
    return v;
}

nlohmann::json Matrix::toJson() const { return toVector(); }

/* ──────── 元素存取 ──────── */
float& Matrix::operator()(int r,int c) { return data(r,c); }
const float& Matrix::operator()(int r,int c) const { return data(r,c); }
int Matrix::getRows() const { return data.rows(); }
int Matrix::getCols() const { return data.cols(); }

/* ──────── 輸出 ──────── */
std::ostream& operator<<(std::ostream& os,const Matrix& m)
{
    os<<"[";
    for(int i=0;i<m.getRows();++i){
        if(i>0) os<<"\n ";
        os<<"[";
        for(int j=0;j<m.getCols();++j){
            os<<m(i,j);
            if(j<m.getCols()-1) os<<", ";
        }
        os<<"]";
    }
    os<<"]";
    return os;
}
