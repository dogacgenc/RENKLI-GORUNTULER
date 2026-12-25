// RENKLI GORUNTULER ODEVI - C++17 + OpenCV 4
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/highgui.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
using namespace std;
using namespace cv;
namespace fs = std::filesystem;
using Clock = chrono::steady_clock;
const string OUT = "sonuclar/";
const double PI = acos(-1.0);

void saveBMP(const string& name, const Mat& img) {
    if (!imwrite(OUT + name + ".bmp", img))
        throw runtime_error("BMP kaydedilemedi: " + name);
}
Mat readBMP(const string& name, int mode = IMREAD_COLOR) {
    Mat img = imread(OUT + name + ".bmp", mode);
    if (img.empty()) throw runtime_error("BMP acilamadi: " + name);
    return img;
}
void show(const string& title, const Mat& img, bool headless) {
    if (!headless) {
        namedWindow(title, WINDOW_NORMAL);
        imshow(title, img); waitKey(0); destroyWindow(title);
    }
}
// 2. Kare kirpma ve 1000x1000'e yeniden boyutlandirma.
Mat square1000(const Mat& src) {
    int s = min(src.cols, src.rows);
    Rect roi((src.cols-s)/2, (src.rows-s)/2, s, s);
    Mat out; resize(src(roi), out, Size(1000,1000), 0,0,INTER_LINEAR);
    return out;
}
// 3. 8K UHD test goruntusu (BGR, 8 bit/kanal).
Mat make8K() {
    Mat img(4320,7680,CV_8UC3);
    for (int y=0; y<img.rows; ++y) {
        Vec3b* row=img.ptr<Vec3b>(y);
        for (int x=0; x<img.cols; ++x) {
            row[x][0]=uchar(255*x/(img.cols-1));
            row[x][1]=uchar(255*y/(img.rows-1));
            row[x][2]=uchar(((x/640+y/540)%2)==0 ? 220 : 45);
        }
    }
    return img;
}
// Her kanali 2'ye bol (tamsayi taban yuvarlamasi).
void halfPixels(Mat& img) {
    CV_Assert(img.type()==CV_8UC3);
    for (int y=0; y<img.rows; ++y) {
        uchar* p=img.ptr<uchar>(y);
        for (int x=0; x<img.cols*3; ++x) p[x]/=2;
    }
}
// 4. OpenCV'de hazir HSI donusumu yok; formulu kendimiz yaziyoruz.
// Cikti kanallari [H,S,I]; H 0..255 (0..360 derece), S,I 0..255.
Mat bgrToHSI(const Mat& bgr) {
    Mat hsi(bgr.size(),CV_8UC3);
    for (int y=0; y<bgr.rows; ++y)
        for (int x=0; x<bgr.cols; ++x) {
            Vec3b p=bgr.at<Vec3b>(y,x);
            double r=p[2]/255.0,g=p[1]/255.0,b=p[0]/255.0;
            double sum=r+g+b,I=sum/3, S=0,H=0;
            if (sum>0) S=1-3*min({r,g,b})/sum;
            if (max({r,g,b})-min({r,g,b})>1e-12) {
                H=atan2(sqrt(3.0)*(g-b),2*r-g-b);
                if (H<0) H+=2*PI;
            }
            hsi.at<Vec3b>(y,x)=Vec3b(
                saturate_cast<uchar>(H*255/(2*PI)),
                saturate_cast<uchar>(255*S),
                saturate_cast<uchar>(255*I));
        }
    return hsi;
}
// 5. Deneysel ten rengi esikleri; 255=ten adayi, 0=ten disi.
Mat skinRGB(const Mat& bgr) {
    Mat mask(bgr.size(),CV_8UC1);
    for (int y=0; y<bgr.rows; ++y)
        for (int x=0; x<bgr.cols; ++x) {
            Vec3b p=bgr.at<Vec3b>(y,x);
            int r=p[2],g=p[1],b=p[0];
            bool skin=r>95 && g>40 && b>20
                && max({r,g,b})-min({r,g,b})>15
                && abs(r-g)>15 && r>g && r>b;
            mask.at<uchar>(y,x)=skin ? 255 : 0;
        }
    return mask;
}
Mat skinHSV(const Mat& hsv) {
    Mat a,b,mask;
    inRange(hsv,Scalar(0,38,50),Scalar(25,173,255),a);
    inRange(hsv,Scalar(170,38,50),Scalar(179,173,255),b);
    bitwise_or(a,b,mask); return mask;
}
Mat skinYCbCr(const Mat& ycrcb) {
    // OpenCV bellek sirasi: Y, Cr, Cb (Cb ve Cr ters degil).
    Mat mask;
    inRange(ycrcb,Scalar(0,133,77),Scalar(255,173,127),mask);
    return mask;
}
Mat redBackground(const Mat& source,const Mat& mask) {
    Mat out(source.size(),source.type(),Scalar(0,0,255)); // BGR: kirmizi
    source.copyTo(out,mask); return out;
}
int main(int argc,char** argv) try {
    string input="ornek_fotograf.jpg"; bool headless=false;
    for (int i=1; i<argc; ++i) {
        if (string(argv[i])=="--headless") headless=true;
        else input=argv[i];
    }
    fs::create_directories(OUT);
    Mat source=imread(input,IMREAD_COLOR);
    if (source.empty()) throw runtime_error("Girdi acilamadi: "+input);

    // 2: 1000x1000 BMP'yi olustur, OpenCV ile ac ve goster.
    saveBMP("02_renkli_1000",square1000(source));
    Mat color=readBMP("02_renkli_1000"),gray;
    show("1000x1000 renkli BMP",color,headless);
    cvtColor(color,gray,COLOR_BGR2GRAY);
    saveBMP("02_gri_1000",gray);
    show("1000x1000 gri BMP",gray,headless);
    ofstream sizes(OUT+"boyutlar.csv"); sizes<<"dosya,bayt,kanal\n";
    for (string n:{"02_renkli_1000","02_gri_1000"}) {
        Mat check=readBMP(n,IMREAD_UNCHANGED);
        sizes<<n<<','<<fs::file_size(OUT+n+".bmp")<<','<<check.channels()<<'\n';
    }

    // 3: olustur, kaydet, yeniden ac; sadece piksel dongusunu olc.
    saveBMP("03_8K_orijinal",make8K());
    Mat large=readBMP("03_8K_orijinal"),half;
    ofstream times(OUT+"sureler.csv"); times<<"deneme,milisaniye\n";
    for (int i=0; i<5; ++i) {
        half=large.clone(); // kopyalama olcum disi
        auto start=Clock::now();
        halfPixels(half);
        auto end=Clock::now();
        double ms=chrono::duration<double,milli>(end-start).count();
        times<<i+1<<','<<setprecision(9)<<ms<<'\n';
        cout<<"8K piksel bolme, deneme "<<i+1<<": "<<ms<<" ms\n";
    }
    saveBMP("03_8K_yari",half);
    Mat halfCheck=readBMP("03_8K_yari");
    for (int y=0; y<large.rows; ++y) {
        const uchar* a=large.ptr<uchar>(y),* b=halfCheck.ptr<uchar>(y);
        for (int x=0; x<large.cols*3; ++x)
            if (b[x]!=a[x]/2) throw runtime_error("8K sonuc hatasi");
    }
    for (string n:{"03_8K_orijinal","03_8K_yari"})
        sizes<<n<<','<<fs::file_size(OUT+n+".bmp")<<",3\n";
    Mat smallBefore,smallAfter;
    resize(large,smallBefore,Size(960,540),0,0,INTER_AREA);
    resize(half,smallAfter,Size(960,540),0,0,INTER_AREA);
    saveBMP("03_onizleme_once",smallBefore);
    saveBMP("03_onizleme_sonra",smallAfter);
    show("8K once (onizleme)",smallBefore,headless);
    show("8K sonra (onizleme)",smallAfter,headless);
    large.release(); half.release(); halfCheck.release();

    // 4: ham renk uzayi kanallarini 3 kanalli BMP'de sakla.
    Mat hsv,hsi,yuv,lab,ycrcb;
    cvtColor(color,hsv,COLOR_BGR2HSV); hsi=bgrToHSI(color);
    cvtColor(color,yuv,COLOR_BGR2YUV); cvtColor(color,lab,COLOR_BGR2Lab);
    cvtColor(color,ycrcb,COLOR_BGR2YCrCb);
    vector<pair<string,Mat>> spaces={{"HSV",hsv},{"HSI",hsi},{"YUV",yuv},{"Lab",lab}};
    for (const auto& item:spaces) {
        string name="04_"+item.first;
        saveBMP(name,item.second);
        Mat check=readBMP(name);
        if (norm(check,item.second,NORM_INF)!=0)
            throw runtime_error("BMP kanal verisi degisti: "+name);
        vector<Mat> channels; split(item.second,channels);
        for (int i=0; i<3; ++i)
            saveBMP(name+"_kanal"+to_string(i+1),channels[i]);
    }

    // 5: ayni fotograf uzerinde uc ayri maske.
    vector<pair<string,Mat>> masks={{"RGB",skinRGB(color)},
        {"YCbCr",skinYCbCr(ycrcb)},{"HSV",skinHSV(hsv)}};
    ofstream ratios(OUT+"ten_oranlari.csv"); ratios<<"yontem,ten_adayi,piksel,oran\n";
    for (const auto& item:masks) {
        string name="05_"+item.first;
        Mat result=redBackground(color,item.second);
        saveBMP(name+"_maske",item.second);
        saveBMP(name+"_sonuc",result);
        int count=countNonZero(item.second);
        ratios<<item.first<<','<<count<<','<<color.total()<<','
              <<setprecision(9)<<100.0*count/color.total()<<'\n';
        show("Ten disi kirmizi - "+item.first,result,headless);
    }
    cout<<"OpenCV "<<CV_VERSION
        <<" | Dosyalar sonuclar/ klasorunde. Tum kontroller basarili.\n";
    return 0;
} catch (const exception& e) {
    cerr<<"Hata: "<<e.what()<<'\n'; return 1;
}
