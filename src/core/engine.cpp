#include "core/engine.hpp"

#include <cstdlib>
#include <dirent.h>
#include <thread>
#include <sys/stat.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

// 整个内核在一个命名空间里：`facer::` 以上是库的边界，
// 也是 `api` 往上早就在用的那个名字（见 RFPLAN §6.1）。
namespace facer {

// ---------------------------------------------------------------------------
// Detector
// ---------------------------------------------------------------------------

Detector::Detector(const std::string& model_path, cv::Size input_shape,
                   float conf_thresh, float nms_thresh, int keep_top_k,
                   const DNNConfig& config, std::vector<cv::String> output_names,
                   const NetPreprocess& preprocess) :
        model(cv::dnn::readNet(model_path)), input_shape(std::move(input_shape)),
        conf_thresh(conf_thresh), nms_thresh(nms_thresh), keep_top_k(keep_top_k),
        preprocess_(preprocess) {
    if (output_names.size() != 3) {
        CV_Error(cv::Error::StsBadArg, "Detector: needs exactly 3 output names (loc, conf, iou)");
    }
    for (const auto& name : output_names) {
        if (name.empty()) {
            CV_Error(cv::Error::StsBadArg, "Detector: empty detector output name");
        }
    }
    // 认头要匹配的是模型的**张量名**（loc/conf/iou，或 cls_8/obj_8/…）。OpenCV 4.x
    // 里 getLayerNames() 含这些名字，但 5.x 的内置引擎会重写计算图，getLayerNames()
    // 只剩 Conv_0/Concat_74 这类内部节点名——张量名只在 getUnconnectedOutLayersNames()
    // 里。两个列表都喂（去重，只在加载时做一次）：4.x 保持原来的超集行为，5.x 也认得出头。
    std::vector<cv::String> head_names = model.getUnconnectedOutLayersNames();
    for (const auto& name : model.getLayerNames()) {
        if (std::find(head_names.begin(), head_names.end(), name) == head_names.end()) {
            head_names.push_back(name);
        }
    }
    head = make_detector_head(head_names, input_shape, output_names);
    model.setPreferableBackend(config.backend);
    model.setPreferableTarget(config.target);
}

std::vector<Face> Detector::detect(const cv::Mat& img) const {
    // identity() 契约下这就是改造前那一行（scale 1.0、无 mean、不换通道），逐位不变。
    // 非 identity 时先原样搬进 float，再走与 face_blob 同一个 apply_preprocess：
    // 两个网络的输入契约不可能说两套话。
    cv::Mat blob = cv::dnn::blobFromImage(img, 1.0, input_shape, cv::Scalar(),
                                          preprocess_.swap_rb);
    if (!preprocess_.is_identity()) {
        apply_preprocess(blob, preprocess_);
    }
    model.setInput(blob);
    // 输出收在局部向量里：不跨调用复用成员缓冲，detect() 里没有任何跨调用状态。
    // （模型本身仍是有状态的：setInput/forward 需要每个工作线程独占一条 pipeline，
    //   这就是 PipelinePool 存在的原因。）
    std::vector<cv::Mat> blobs;
    model.forward(blobs, head->outputNames());
    std::vector<Face> dets = head->decode(blobs, conf_thresh);
    if (!dets.empty()) {
        nms(dets, nms_thresh);
        if (dets.size() > static_cast<size_t>(keep_top_k)) {
            dets.erase(dets.begin() + keep_top_k, dets.end());
        }
    }
    return dets;
}

// ---------------------------------------------------------------------------
// 注册目录扫描
// ---------------------------------------------------------------------------

std::vector<std::string> list_person_dirs(const std::string& path) {
    std::vector<std::string> dirs;
    DIR* dirp = opendir(path.c_str());
    if (dirp == nullptr) {
        return dirs;
    }
    struct dirent* dp;
    while ((dp = readdir(dirp)) != nullptr) {
        std::string name = dp->d_name;
        if (name == "." || name == "..") {
            continue;
        }
        std::string full_path = path + "/" + name;
        struct stat st;
        if (stat(full_path.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) {
            dirs.push_back(name);
        }
    }
    closedir(dirp);
    std::sort(dirs.begin(), dirs.end());
    return dirs;
}

namespace {

// ArcFace 标准 5 点参考模板（112x112 帧），嵌入模型训练时使用的对齐约定。
// 槽位顺序：[0]=眼睛A, [1]=眼睛B, [2]=嘴A, [3]=鼻, [4]=嘴B
// 数值来源：insightface / ArcFace 默认 arcface_src。
const float ARC_TEMPLATE[5][2] = {
    {38.2946f, 51.6963f},
    {73.5318f, 51.5014f},
    {41.5493f, 92.3655f},
    {56.0252f, 71.7366f},
    {70.7299f, 92.5066f},
};

// 最小二乘拟合相似变换（旋转+均匀缩放+平移，4 自由度），把 src 映射到 dst。
// 闭式解：把 (a+bi) 当作复数缩放因子，a = Σdot/A，b = Σcross/A。
cv::Mat fit_similarity(const std::array<cv::Point2f, 5>& src,
                       const std::array<cv::Point2f, 5>& dst,
                       double* rms_out) {
    cv::Point2f sc(0.f, 0.f), dc(0.f, 0.f);
    for (int i = 0; i < 5; ++i) { sc += src[i]; dc += dst[i]; }
    sc *= 0.2f;
    dc *= 0.2f;

    double A = 0.0, C = 0.0, B = 0.0;
    for (int i = 0; i < 5; ++i) {
        double px = src[i].x - sc.x, py = src[i].y - sc.y;
        double qx = dst[i].x - dc.x, qy = dst[i].y - dc.y;
        A += px * px + py * py;
        C += px * qx + py * qy;
        B += px * qy - py * qx;
    }
    if (A < 1e-9) {
        return {};
    }

    const double a = C / A;
    const double b = B / A;
    const double tx = dc.x - (a * sc.x - b * sc.y);
    const double ty = dc.y - (b * sc.x + a * sc.y);

    if (rms_out) {
        double rss = 0.0;
        for (int i = 0; i < 5; ++i) {
            double x = a * src[i].x - b * src[i].y + tx;
            double y = b * src[i].x + a * src[i].y + ty;
            rss += (x - dst[i].x) * (x - dst[i].x) + (y - dst[i].y) * (y - dst[i].y);
        }
        *rms_out = std::sqrt(rss / 5.0);
    }

    // OpenCV 5 删掉了 `cv::Mat_<T>(rows, cols) << v, v, ...` 这个逗号初始化器。
    // Matx 在两代 API 里都在，转成 Mat 后就是同一个 CV_64F 2x3 连续矩阵（数值逐位不变）。
    return cv::Mat(cv::Matx23d(a, -b, tx, b, a, ty));
}

}  // namespace

// ---------------------------------------------------------------------------
// 对齐
// ---------------------------------------------------------------------------

cv::Mat align_face(const cv::Mat& face_roi,
                   const Landmarks_5& lm,
                   const cv::Size& output_size) {
    if (face_roi.empty() || output_size.width <= 0 || output_size.height <= 0) {
        return {};
    }

    // 沉默假设：模板按 output_size 逐轴缩放（fx/fy 可以不等），而下面的
    // fit_similarity 只拟合"旋转 + 均匀缩放 + 平移"（4 自由度）。output_size 宽≠高
    // 时模板被各向异性拉伸、拟合却是各向同性的，残差会变大 —— 对齐仍然工作，
    // 只是悄悄变成近似。当前所有调用方传的都是 extractor.inputSize()（方形，契约
    // 如此），所以这条路径今天不会触发；哪天接入非方形输出的嵌入模型，要么这里
    // 改用 min(fx, fy) 保持模板方形，要么把拟合升级到带各向异性缩放的仿射。
    const float fx = static_cast<float>(output_size.width) / 112.0f;
    const float fy = static_cast<float>(output_size.height) / 112.0f;
    std::array<cv::Point2f, 5> dst;
    for (int i = 0; i < 5; ++i) {
        dst[i] = cv::Point2f(ARC_TEMPLATE[i][0] * fx, ARC_TEMPLATE[i][1] * fy);
    }

    std::array<cv::Point2f, 5> base;
    base[0] = lm.right_eye;
    base[1] = lm.left_eye;
    base[2] = lm.mouth_left;
    base[3] = lm.nose_tip;
    base[4] = lm.mouth_right;

    // YuNet 的 left/right 指人物自身左右，模板槽位按图像方位定义，两者可能左右相反。
    // 枚举眼睛/嘴的两两交换，取拟合残差最小的配对。
    cv::Mat best;
    double best_rms = std::numeric_limits<double>::max();
    for (int swap_eyes = 0; swap_eyes < 2; ++swap_eyes) {
        for (int swap_mouth = 0; swap_mouth < 2; ++swap_mouth) {
            std::array<cv::Point2f, 5> src = base;
            if (swap_eyes) std::swap(src[0], src[1]);
            if (swap_mouth) std::swap(src[2], src[4]);

            double rms = 0.0;
            cv::Mat M = fit_similarity(src, dst, &rms);
            if (M.empty()) continue;
            if (rms < best_rms) {
                best_rms = rms;
                best = M;
            }
        }
    }
    if (best.empty()) {
        return {};
    }

    cv::Mat aligned;
    cv::warpAffine(face_roi, aligned, best, output_size);
    return aligned;
}

cv::Mat align_detection(const cv::Mat& img, const Face& det,
                        const cv::Size& detection_shape,
                        const cv::Size& output_size,
                        int border_mode) {
    if (img.empty() || detection_shape.width <= 0 || detection_shape.height <= 0) {
        return {};
    }

    const float sx = static_cast<float>(img.cols) / detection_shape.width;
    const float sy = static_cast<float>(img.rows) / detection_shape.height;

    Landmarks_5 lm;
    lm.right_eye    = cv::Point2f(det.landmarks.right_eye.x * sx,    det.landmarks.right_eye.y * sy);
    lm.left_eye     = cv::Point2f(det.landmarks.left_eye.x * sx,     det.landmarks.left_eye.y * sy);
    lm.mouth_left   = cv::Point2f(det.landmarks.mouth_left.x * sx,   det.landmarks.mouth_left.y * sy);
    lm.nose_tip     = cv::Point2f(det.landmarks.nose_tip.x * sx,     det.landmarks.nose_tip.y * sy);
    lm.mouth_right  = cv::Point2f(det.landmarks.mouth_right.x * sx,  det.landmarks.mouth_right.y * sy);

    const float eye_dist = cv::norm(lm.left_eye - lm.right_eye);
    if (!(eye_dist > 1e-3f)) {
        return {};
    }

    const float side = 3.2f * eye_dist;
    if (!(side < 1e6f)) {
        return {};
    }
    cv::Point2f center = (lm.right_eye + lm.left_eye + lm.mouth_left +
                          lm.nose_tip + lm.mouth_right) * 0.2f;

    const int x = cvRound(center.x - side * 0.5f);
    const int y = cvRound(center.y - side * 0.5f);
    const int w = cvRound(side);
    const int h = cvRound(side);

    const cv::Rect ideal(x, y, w, h);
    const cv::Rect image_rect(0, 0, img.cols, img.rows);
    const cv::Rect valid = ideal & image_rect;
    if (valid.area() <= 0) {
        return {};
    }

    cv::Mat face_roi;
    cv::Point2f win_tl;
    if (valid == ideal) {
        face_roi = img(valid);
        win_tl = cv::Point2f(static_cast<float>(x), static_cast<float>(y));
    } else if (static_cast<long long>(w) * h <= 4LL * static_cast<long long>(img.total())) {
        const int top    = valid.y - y;
        const int bottom = (y + h) - (valid.y + valid.height);
        const int left   = valid.x - x;
        const int right  = (x + w) - (valid.x + valid.width);
        cv::copyMakeBorder(img(valid), face_roi, top, bottom, left, right,
                           border_mode | cv::BORDER_ISOLATED);
        win_tl = cv::Point2f(static_cast<float>(x), static_cast<float>(y));
    } else {
        face_roi = img(valid);
        win_tl = cv::Point2f(static_cast<float>(valid.x), static_cast<float>(valid.y));
    }

    lm.right_eye   -= win_tl;
    lm.left_eye    -= win_tl;
    lm.mouth_left  -= win_tl;
    lm.nose_tip    -= win_tl;
    lm.mouth_right -= win_tl;

    return align_face(face_roi, lm, output_size);
}

// ---------------------------------------------------------------------------
// 特征提取
// ---------------------------------------------------------------------------

cv::Mat extract_face_feature(const cv::Mat& img, const Face& det,
                             FeatureExtractor& extractor,
                             const cv::Size& detection_shape) {
    cv::Mat aligned = align_detection(img, det, detection_shape, extractor.inputSize(),
                                      extractor.align_border());
    if (aligned.empty()) {
        return {};
    }
    return extractor.extract(aligned);
}

std::vector<cv::Mat> extract_face_features(const cv::Mat& img,
                                           const std::vector<Face>& dets,
                                           FeatureExtractor& extractor,
                                           const cv::Size& detection_shape) {
    std::vector<cv::Mat> features(dets.size());
    if (dets.empty()) {
        return features;
    }

    const cv::Size out_size = extractor.inputSize();
    std::vector<cv::Mat> aligned;
    std::vector<int> index_map;
    aligned.reserve(dets.size());
    index_map.reserve(dets.size());
    for (int d = 0; d < static_cast<int>(dets.size()); ++d) {
        cv::Mat a = align_detection(img, dets[d], detection_shape, out_size,
                                    extractor.align_border());
        if (!a.empty()) {
            aligned.push_back(std::move(a));
            index_map.push_back(d);
        }
    }
    if (aligned.empty()) {
        return features;
    }

    std::vector<cv::Mat> feats;
    if (extractor.batch_mode()) {
        feats = extractor.extract_batch(aligned);
    } else {
        feats.reserve(aligned.size());
        for (const auto& m : aligned) {
            feats.push_back(extractor.extract(m));
        }
    }

    for (size_t k = 0; k < feats.size() && k < index_map.size(); ++k) {
        features[index_map[k]] = std::move(feats[k]);
    }
    return features;
}

bool features_from_img(const cv::Mat& img, Detector& detector,
                       FeatureExtractor& extractor, std::vector<cv::Mat>& features,
                       const cv::Size& display_shape, int rfactor) {
    // 内部 clone，避免修改调用方传入的原始图像
    cv::Mat work = letterbox(img, display_shape);

    std::vector<Face> dets = detector.detect(work);
    if (dets.empty()) {
        return false;
    }

    features = extract_face_features(work, dets, extractor, detector.shape());
    return true;
}

// ---------------------------------------------------------------------------
// FeatureExtractor
// ---------------------------------------------------------------------------

FeatureExtractor::FeatureExtractor(const std::string& model_path,
                                   cv::Size input_shape,
                                   const DNNConfig& config,
                                   const NetPreprocess& preprocess) :
        model(cv::dnn::readNet(model_path)),
        input_shape(std::move(input_shape)),
        preprocess_(preprocess) {
    model.setPreferableBackend(config.backend);
    model.setPreferableTarget(config.target);
    // 实测：CPU 后端 batch 无收益（OpenCV 逐样本跑图 + 内部 blob 重建），
    // 仅 GPU/NPU 等异步后端启用批量前向。
    batch_mode_ = (config.target != cv::dnn::DNN_TARGET_CPU);
}

// 契约里的逐通道仿射，作用在 blob 的通道平面上。blobFromImages 的输出是连续的
// [N,C,H,W]（CV_32F），所以每段通道平面是一段连续内存，第 i 段属于通道 i % C：
// 一个平面一趟乘法，无临时 Mat。112x112x3 = 37,632 个 float，实测 <0.05 ms，
// 而一次 embed 是 4.5 ms 量级 —— 非默认约定的代价 <1%；默认约定不进这里（见 face_blob）。
void apply_preprocess(cv::Mat& blob, const NetPreprocess& pre) {
    CV_Assert(blob.dims == 4 && blob.size[1] == 3 &&
              blob.depth() == CV_32F && blob.isContinuous());
    const size_t hw = static_cast<size_t>(blob.size[2]) * static_cast<size_t>(blob.size[3]);
    const int channels = blob.size[1];
    const int planes = static_cast<int>(blob.total() / hw);
    float* base = blob.ptr<float>(0);
    for (int i = 0; i < planes; ++i) {
        const int c = i % channels;
        const float a = static_cast<float>(pre.inv_std[c]);
        const float b = static_cast<float>(-pre.mean[c] * pre.inv_std[c]);
        float* q = base + static_cast<size_t>(i) * hw;
        for (size_t x = 0; x < hw; ++x) {
            q[x] = q[x] * a + b;
        }
    }
}

// 对齐好的人脸 -> 网络输入 blob。它是**自由函数**并且写在头文件里，不是为了风格：这个
// 契约要在没有权重的 CI 里测（tests/preprocess.cpp）—— 它是最值得测的那类代码，错值不
// 报错，只是所有分数变差。
cv::Mat face_blob(const std::vector<cv::Mat>& imgs, const cv::Size& input_shape,
                  const NetPreprocess& pre) {
    if (imgs.empty()) {
        return {};
    }
    cv::Mat blob;
    if (pre.is_arcface()) {
        // 默认契约：走改造前那条式子，逐位不改（README / docs 里已发布的分数——自匹配
        // 1.0000、跨人 -0.028715——全建立在这条式子上），而且零额外 pass。这件事由
        // tests/preprocess.cpp 穷举 u8 的 256 个取值逐位断言，不靠这段注释。
        cv::dnn::blobFromImages(imgs, blob, 1. / 255., input_shape, cv::Scalar(),
                                true, false);
        blob = (blob - 0.5) / 0.5;
        return blob;
    }
    // 非默认约定：先原样搬进 float（u8 -> float 精确），再按契约仿射。
    // 不借道 blobFromImage 的 mean/scalefactor：旧签名只能传**标量** scalefactor，表达不了
    // per-channel std；新签名（Image2BlobParams）要 4.11+，而且它的公式顺序跨版本变过。
    cv::dnn::blobFromImages(imgs, blob, 1.0, input_shape, cv::Scalar(),
                            pre.swap_rb, false);
    apply_preprocess(blob, pre);
    return blob;
}

cv::Mat FeatureExtractor::extract(const cv::Mat& img) const {
    cv::Mat output;
    model.setInput(face_blob({img}, input_shape, preprocess_));
    // copyTo 的深拷贝是**有意的防御**，不是浪费：forward() 返回 Mat 的所有权契约
    // 跨引擎/版本没有文档保证 —— 5.1 的 graph engine 实测稳定（两次提取后第一个
    // 特征的范数不变，harness 验证过），但 4.x 经典引擎未验证，而 CI 跑的是发行版
    // 4.x。特征是要逃给调用方缓存/比较的，一次 512-float 的 memcpy（µs 级，相对
    // 5.94 ms 的 embed 可忽略）换"调用方永远持有自己的副本"，值。不要"优化"成
    // move 或直接返回 forward()。
    model.forward().copyTo(output);
    return output;
}

std::vector<cv::Mat> FeatureExtractor::extract_batch(const std::vector<cv::Mat>& imgs) const {
    std::vector<cv::Mat> results;
    if (imgs.empty()) {
        return results;
    }

    // 与单张路径同一个 face_blob：两条路径共用一个预处理，它们不可能说两套话。
    model.setInput(face_blob(imgs, input_shape, preprocess_));
    cv::Mat output = model.forward();

    int num = static_cast<int>(imgs.size());
    int dims = output.dims;
    int per_sample = 1;
    for (int d = 1; d < dims; ++d) {
        per_sample *= output.size[d];
    }

    cv::Mat flat = output.reshape(1, num); // num x per_sample
    results.reserve(num);
    for (int i = 0; i < num; ++i) {
        results.push_back(flat.row(i).clone());
    }
    return results;
}

// ---------------------------------------------------------------------------
// 相似度
// ---------------------------------------------------------------------------

double NormSimilarity::similarity(const cv::Mat& feature, const cv::Mat& ref_feature) {
    cv::Mat t;
    cv::normalize(feature, t);
    return 2 - cv::norm(t - ref_feature);
}

bool NormSimilarity::feature_fusion(std::vector<cv::Mat>& features, cv::Mat& feature) {
    if (features.empty()) {
        return false;
    }
    feature = cv::Mat::zeros(features[0].size(), features[0].type());
    for (const auto& f : features) {
        feature += f;
    }
    feature /= static_cast<double>(features.size());
    return true;
}

namespace {

// 单趟手写字面量累加：dot 和 ‖·‖² 一次循环算完，零临时 Mat。
// 累加用 double：512 维 float 特征的点积在 float 里累加会损失几位尾数，
// 这里换来的是与 OpenCV 内部实现无关的、更稳的数值。
template <typename T>
double dot_and_sqnorm(const cv::Mat& a, const cv::Mat& b) {
    const size_t n = a.total();
    const T* pa = a.ptr<const T>();
    const T* pb = b.ptr<const T>();
    double dot = 0.0, sq = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double x = static_cast<double>(pa[i]);
        dot += x * static_cast<double>(pb[i]);
        sq  += x * x;
    }
    return dot / std::sqrt(sq);
}

}  // namespace

double CosSimilarity::similarity(const cv::Mat& feature, const cv::Mat& ref_feature) {
    // 不用 dot()/norm()：那两次调用各自隐式构造一个临时 Mat（dot 要 ref 的连续副本，
    // norm 要 feature 的副本），而这是 1:N 的**内层循环** —— N 人画廊每次查询曾经
    // 分配 2N 个临时 Mat。stored 侧按契约是 unit-norm，query 侧不是，所以 ‖query‖
    // 仍要算 —— 但算它是一趟累加，不是两次分配。
    // 前提：两侧连续（本仓库所有特征生产方 —— normalize / fusion / extract 的输出 ——
    // 都满足）；非常规深度或不连续时落回旧路径，语义不变。
    // 数值：与点积顺序和的差别在 ulp 级，锚点 compare alice↔bob = -0.189673 逐位不动
    //（改后实测复核）。
    if (feature.isContinuous() && ref_feature.isContinuous() &&
        feature.type() == ref_feature.type()) {
        if (feature.type() == CV_32F) {
            return dot_and_sqnorm<float>(feature, ref_feature);
        }
        if (feature.type() == CV_64F) {
            return dot_and_sqnorm<double>(feature, ref_feature);
        }
    }
    return feature.dot(ref_feature) / (cv::norm(feature));
}

bool CosSimilarity::feature_fusion(std::vector<cv::Mat>& features, cv::Mat& feature) {
    if (features.empty()) {
        return false;
    }
    feature = cv::Mat::zeros(features[0].size(), features[0].type());
    for (const auto& f : features) {
        cv::Mat normalized;
        cv::normalize(f, normalized);
        feature += normalized;
    }
    cv::normalize(feature, feature);
    return true;
}

}  // namespace facer

