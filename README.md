# Dự báo Giá Bất động sản Đô thị (Urban Real Estate Valuation)
**Học phần:** Khai phá Dữ liệu (CO3029) - Học kỳ HK261  
**Đề tài 06:** Dự báo Giá Bất động sản Đô thị (Ames Housing Dataset)

## 1. Thành viên nhóm
Nguyễn Đỗ Đăng Khoa- 2311615


## 2. Hướng dẫn cài đặt và chạy Demo
1. Clone repository:
   ```bash
   git clone [https://github.com/](https://github.com/)<ten-tai-khoan>/CO3029-Real-Estate-Valuation.git
   cd CO3029-Real-Estate-Valuation
Cài đặt thư viện:

Bash
pip install -r requirements.txt
Khởi chạy ứng dụng định giá bất động sản:

Bash
streamlit run app/app.py
3. Tóm tắt kết quả mô hình
Tiền xử lý: Biến đổi Log1p biến mục tiêu SalePrice, lọc ngoại biên, tạo đặc trưng tổng diện tích (TotalSF) và tuổi nhà (HouseAge).

Mô hình triển khai: Ridge, Lasso, ElasticNet, Gradient Boosting, LightGBM và Stacking Ensemble (đánh giá qua 5-Fold Cross-Validation).

4. Tuyên bố Liêm chính học thuật & Công cụ AI
Nhóm cam kết tự thực hiện toàn bộ quy trình phân tích, huấn luyện và đánh giá mô hình. Công cụ AI (Gemini) được sử dụng để hỗ trợ gợi ý cấu trúc thư mục, tối ưu hóa cú pháp trực quan hóa SHAP và khung giao diện Streamlit; toàn bộ mã nguồn đã được nhóm kiểm thử, hiệu chỉnh và hiểu rõ nguyên lý hoạt động.
