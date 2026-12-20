# DS201 – Lab 5: Transformer Encoder cho Phân loại và Gán nhãn chuỗi

Họ và tên: Đặng Nguyễn Tú Trinh 
MSSV: 24521858 
Lớp: DS201.R11.1 

## 1. Giới thiệu

Repository này chứa bài thực hành Lab 5 của học phần **DS201 – Deep Learning trong Khoa học Dữ liệu**. Nội dung tập trung vào việc xây dựng và huấn luyện mô hình **Transformer Encoder** cho hai bài toán xử lý ngôn ngữ tự nhiên:

- **Bài 1 – Phân loại domain:** Phân loại nội dung bình luận vào 4 lĩnh vực trên bộ dữ liệu UIT-ViOCD.
- **Bài 2 – Nhận diện thực thể (NER):** Gán nhãn chuỗi và nhận diện các thực thể trong văn bản tiếng Việt trên bộ dữ liệu PhoNER_COVID19.

Notebook triển khai các thành phần chính của Transformer Encoder, bao gồm Embedding, Positional Encoding, Scaled Dot-Product Attention, Multi-Head Self-Attention, Feed-Forward Network và các lớp đầu ra phục vụ từng tác vụ.

## 2. Cấu trúc repository

```text
.
├── 24521858_DangNguyenTuTrinh_Lab5.ipynb
├── DS201_Lab5_BaoCao.docx
└── README.md
```

- `24521858_DangNguyenTuTrinh_Lab5.ipynb`: Notebook chứa mã nguồn triển khai, quá trình huấn luyện, đánh giá và kết quả thực nghiệm.
- `DS201_Lab5_BaoCao.docx`: Báo cáo trình bày phương pháp, kết quả và nhận xét cho các bài tập.
- `README.md`: Tài liệu giới thiệu và hướng dẫn sử dụng repository.

## 3. Dữ liệu sử dụng

### 3.1. UIT-ViOCD

Sử dụng cho bài toán phân loại domain của bình luận tiếng Việt.

| Tập dữ liệu | Số lượng |
|---|---:|
| Train | 4.387 |
| Dev | 548 |
| Test | 549 |

Bốn nhãn phân loại:

- `app`
- `cosmetic`
- `fashion`
- `mobile`

Trong bài thực nghiệm, trường `domain` được sử dụng làm nhãn phân loại.

### 3.2. PhoNER_COVID19

Sử dụng cho bài toán nhận diện thực thể có tên (Named Entity Recognition).

| Tập dữ liệu | Số lượng câu |
|---|---:|
| Train | 5.027 |
| Dev | 2.000 |
| Test | 3.000 |

Dữ liệu sử dụng phiên bản syllable với 21 nhãn BIO, tương ứng với 10 loại thực thể và nhãn `O`.

Nguồn dữ liệu: [PhoNER_COVID19 – VinAIResearch](https://github.com/VinAIResearch/PhoNER_COVID19).

## 4. Phương pháp và cấu hình mô hình

Hai bài toán sử dụng kiến trúc Transformer Encoder với cấu hình thực nghiệm:

| Thành phần | Cấu hình |
|---|---|
| Số Encoder layers | 3 |
| `d_model` | 256 |
| Số attention heads | 8 |
| `d_ff` | 1024 |
| Dropout | 0.1 |
| Batch size | 32 |
| Optimizer | AdamW |
| Learning rate | 3e-4 |
| Weight decay | 0.01 |
| Số epoch tối đa | 15 |
| Early stopping patience | 3 |

Mô hình sử dụng Sinusoidal Positional Encoding để bổ sung thông tin vị trí cho các token. Các trọng số được khởi tạo và huấn luyện từ đầu, không sử dụng pretrained model.

## 5. Nội dung thực nghiệm và kết quả

### Bài 1 – Transformer Encoder cho phân loại domain

**Mục tiêu:** Xây dựng mô hình phân loại bình luận tiếng Việt vào một trong bốn domain của UIT-ViOCD.

**Cách triển khai:**
1. Chuẩn hóa văn bản và xây dựng vocabulary từ tập train.
2. Chuyển token thành token ID và tạo batch có padding.
3. Đưa dữ liệu qua Transformer Encoder.
4. Sử dụng Masked Mean Pooling để tạo biểu diễn cấp câu.
5. Đưa biểu diễn qua Linear Classification Head để dự đoán domain.
6. Huấn luyện và lựa chọn checkpoint dựa trên Macro-F1 của tập dev.

**Đánh giá:**

- Accuracy trên tập test.
- Macro-F1 trên tập test.
- F1-score của từng domain.
- Confusion Matrix.
- Biểu đồ Train Loss và Dev Macro-F1 theo epoch.

**Nhận xét:** Macro-F1 được sử dụng làm độ đo chính để đánh giá khả năng phân loại giữa các domain, tránh việc kết quả bị chi phối quá nhiều bởi những lớp có số lượng mẫu lớn hơn. Confusion Matrix giúp quan sát các cặp domain mà mô hình dễ nhầm lẫn.

### Bài 2 – Transformer Encoder cho nhận diện thực thể (NER)

**Mục tiêu:** Xây dựng mô hình gán nhãn chuỗi để nhận diện các thực thể trong văn bản tiếng Việt thuộc bộ dữ liệu PhoNER_COVID19.

**Cách triển khai:**
1. Đọc dữ liệu theo định dạng syllable và chuẩn hóa Unicode.
2. Xây dựng vocabulary và ánh xạ nhãn BIO thành ID.
3. Giữ nguyên sự tương ứng giữa token và nhãn thực thể.
4. Tạo batch với padding; sử dụng nhãn `-100` để bỏ qua các vị trí padding khi tính loss.
5. Đưa biểu diễn của từng token qua Transformer Encoder.
6. Sử dụng Linear Token Classification Head để dự đoán nhãn cho từng token.
7. Huấn luyện và lựa chọn checkpoint dựa trên Entity-F1 của tập dev.

**Đánh giá:**

- Entity Precision trên tập test.
- Entity Recall trên tập test.
- Entity F1 trên tập test.
- F1-score của từng loại thực thể.
- Biểu đồ Train Loss và Dev Entity-F1 theo epoch.

**Nhận xét:** Bài toán NER được đánh giá bằng Entity-F1 sử dụng thư viện `seqeval` với chế độ strict IOB2. Một thực thể chỉ được xem là dự đoán chính xác khi cả loại thực thể và ranh giới của thực thể đều đúng. Token Accuracy chỉ được sử dụng làm chỉ số tham khảo, không thay thế Entity-F1.

## 6. Cách chạy notebook

### Yêu cầu môi trường

- Python 3.12
- PyTorch
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- seqeval

Cài đặt các thư viện cần thiết:

```bash
pip install --use-pep517 torch numpy pandas matplotlib scikit-learn seqeval
```

### Thực hiện

1. Clone repository về máy:

```bash
git clone <GITHUB_REPOSITORY_URL>
```

2. Mở repository và khởi chạy notebook:

```text
24521858_DangNguyenTuTrinh_Lab5.ipynb
```

3. Có thể chạy notebook trên Google Colab hoặc Jupyter Notebook.

4. Chọn môi trường GPU nếu có để giảm thời gian huấn luyện.

5. Chạy các cell theo thứ tự từ đầu đến cuối bằng **Run All**.

Notebook mặc định sử dụng:

```python
RUN_MODE = 'full'
```

Chế độ `full` sử dụng cấu hình dành cho bài tập về nhà ở Phần C. Có thể chuyển sang `quick` để chạy thử với cấu hình nhỏ hơn trong Phần A và B. Khi thay đổi chế độ, cần khởi động lại kernel và chạy lại notebook.

**Lưu ý:** Kết quả ở chế độ `quick` không thay thế kết quả thực nghiệm của chế độ `full`.

## 7. Kết luận

Lab 5 triển khai hai ứng dụng của Transformer Encoder trong xử lý ngôn ngữ tự nhiên: phân loại văn bản và nhận diện thực thể. Qua hai bài toán, notebook thể hiện cách xây dựng kiến trúc Encoder, xử lý padding, sử dụng positional encoding, huấn luyện mô hình và lựa chọn checkpoint dựa trên tập dev.

Các kết quả thực nghiệm, biểu đồ đánh giá, confusion matrix và nhận xét chi tiết được trình bày trong notebook và báo cáo đi kèm repository.

## 8. Tài liệu tham khảo

1. Vaswani, A. et al. (2017). *Attention Is All You Need*. NeurIPS.
   https://proceedings.neurips.cc/paper_files/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf

2. UIT-ViOCD Dataset.
   https://huggingface.co/datasets/tarudesu/ViOCD

3. VinAIResearch. *PhoNER_COVID19*.
   https://github.com/VinAIResearch/PhoNER_COVID19

4. PyTorch Documentation – MultiheadAttention.
   https://docs.pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html

5. seqeval.
   https://github.com/chakki-works/seqeval
