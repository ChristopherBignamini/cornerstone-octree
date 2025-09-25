#include "cstone/domain/domain.hpp"
#include "cstone/tree/definitions.h"

#include "H5Cpp.h"

#include <fstream>
#include <vector>
#include <random>

using Real    = double;
using KeyType = unsigned;

const std::string dataset_name = "/PartType1/Coordinates";


void loadHDF5(std::string filename, std::vector<Real>& x, std::vector<Real>& y, std::vector<Real>& z,
              std::vector<Real>& h) {

    H5::H5File file(filename, H5F_ACC_RDONLY);
    H5::DataSet dataset = file.openDataSet(dataset_name);

    // Get dataspace (dimensions)
    H5::DataSpace dataspace = dataset.getSpace();
    hsize_t dims[2];
    int ndims = dataspace.getSimpleExtentDims(dims, nullptr);

    std::cout << "Dataset has " << ndims << " dimensions: "
            << dims[0] << " x " << dims[1] << std::endl;

    // Read into std::vector<double>
    std::vector<double> data(dims[0] * dims[1]);
    dataset.read(data.data(), H5::PredType::NATIVE_DOUBLE);

    // Print first 5 particles
    for (size_t i = 0; i < 5; i++) {
        std::cout << "Particle " << i
                    << " : (" << data[i*3]
                    << ", " << data[i*3+1]
                    << ", " << data[i*3+2] << ")\n";
    }
    x.resize(dims[0]);
    y.resize(dims[0]);
    z.resize(dims[0]);
    h.resize(dims[0]);

    for(unsigned int i = 0; i < dims[0]; i++)
    {
        x[i] = data[i*3];
        y[i] = data[i*3+1];
        z[i] = data[i*3+2];
        h[i] = 0.00005;
    }
}

// Generate a 3D Gaussian distribution of particles inside the given box
static void generateGaussianParticles(
    unsigned N,
    const std::array<Real,3>& mean,
    const std::array<Real,3>& sigma,
    Real hVal,
    const cstone::Box<Real>& box,
    bool clampToBox,
    std::vector<Real>& x,
    std::vector<Real>& y,
    std::vector<Real>& z,
    std::vector<Real>& h)
{
    std::mt19937_64 rng(123456789ULL);
    std::normal_distribution<Real> nx(mean[0], sigma[0]);
    std::normal_distribution<Real> ny(mean[1], sigma[1]);
    std::normal_distribution<Real> nz(mean[2], sigma[2]);

    x.resize(N);
    y.resize(N);
    z.resize(N);
    h.resize(N, hVal);

    auto clamp = [](Real v, Real a, Real b) { return std::min(std::max(v, a), b); };
    for (unsigned i = 0; i < N; ++i)
    {
        Real xi = nx(rng);
        Real yi = ny(rng);
        Real zi = nz(rng);
        if (clampToBox)
        {
            xi = clamp(xi, box.xmin(), box.xmax());
            yi = clamp(yi, box.ymin(), box.ymax());
            zi = clamp(zi, box.zmin(), box.zmax());
        }
        x[i] = xi;
        y[i] = yi;
        z[i] = zi;
    }
}


int main()
{

    MPI_Init(nullptr, nullptr);

    int rank = 1, numRanks = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &numRanks);

    // Domain box
    cstone::Box<Real> box{0, 1};

    // // fill x,y,z,h with some initial values on each rank
    // std::vector<Real> x{-0.4, 0.6};
    // std::vector<Real> y{-0.4, 0.6};
    // std::vector<Real> z{-0.4, 0.6};
    // std::vector<Real> h{0.001, 0.001};

    std::vector<Real> x;
    std::vector<Real> y;
    std::vector<Real> z;
    std::vector<Real> h;

    // Toggle to use synthetic Gaussian particles instead of loading from file
    const bool useGaussian = true;
    if (useGaussian)
    {
        std::array<Real,3> mean{0.5, 0.5, 0.5};
        std::array<Real,3> sigma{0.01, 0.01, 0.01};
        unsigned N = 50; // adjust as needed
        Real hVal = 0.00005;
        generateGaussianParticles(N, mean, sigma, hVal, box, false, x, y, z, h);
    }
    else
    {
        std::string hdf5filename = "/capstor/scratch/cscs/bignamic/ART4SKAWorks/pkdgrav3/pkdgrav3_example_runs/example.01000.0";
        loadHDF5(hdf5filename, x, y, z, h);
    }

    x.push_back(0.95);
    y.push_back(0.95);
    z.push_back(0.95);
    h.push_back(0.00005);
    x.push_back(0.05);
    y.push_back(0.05);
    z.push_back(0.05);
    h.push_back(0.00005);

    std::vector<KeyType> keys(x.size());
    std::vector<Real> s1, s2, s3;
//    cstone::keygen(box, x, y, z, keys.data(), 0, x.size());
    // uint64_t numParticlesGlobal = x.size();
    // uint64_t bucketSizeFocus = 64;
    // uint64_t bucketSize = std::max(bucketSizeFocus, numParticlesGlobal / (100 * numRanks));
    uint64_t bucketSizeFocus = 4;
    uint64_t bucketSize = 4;
    float theta = 1.;
    cstone::Domain<KeyType, Real> domain(rank, numRanks, bucketSize, bucketSizeFocus, theta, cstone::Box<Real>{0, 1}) ;

    domain.sync(keys, x, y, z, h, std::tuple{}, std::tie(s1, s2, s3));


    std::cout<<"Max tree level: "<<cstone::maxTreeLevel<KeyType>{}<<std::endl;
    std::cout<<"Number of particles on rank "<<rank<<": "<<domain.nParticles()<<std::endl;
    std::cout<<"Rank domain index start stop: "<<domain.startIndex()<<" "<<domain.endIndex()<<std::endl;
    std::cout<<"Rank positions "<<std::endl;
    for(unsigned int i = 0; i < domain.nParticles(); ++i)
    {
        std::cout<<i<<": "<<x[domain.startIndex()+i]<<" "<<y[domain.startIndex()+i]<<" "<<z[domain.startIndex()+i]<<" h: "<<h[domain.startIndex()+i]<<std::endl;
    }

    std::cout<<"GLOBAL TREE"<<std::endl;
    auto globalTree = domain.globalTree();
    cstone::OctreeView<KeyType> globalOctreeData = globalTree.data();
    std::cout<<"Number of numLeafNodes: "<<globalOctreeData.numLeafNodes<<std::endl;
    std::cout<<"Number of numInternalNodes: "<<globalOctreeData.numInternalNodes<<std::endl;
    std::cout<<"Number of numNodes: "<<globalOctreeData.numNodes<<std::endl;

    std::cout<<"Prefixes: "<<std::endl;
    for(unsigned int i = 0; i < globalOctreeData.numNodes; ++i)
    {
        std::cout<<i<<": "<<globalOctreeData.prefixes[i]<<std::endl;
    }
    std::cout<<"childOffsets: "<<std::endl;
    for(unsigned int i = 0; i < globalOctreeData.numNodes; ++i)
    {
        std::cout<<i<<": "<<globalOctreeData.childOffsets[i]<<std::endl;
    }
    std::cout<<"parents: "<<std::endl;
    for(unsigned int i = 0; i < (globalOctreeData.numNodes - 1)/8; ++i)
    {
        std::cout<<i<<": "<<globalOctreeData.parents[i]<<std::endl;
    }
    std::cout<<"internalToLeaf: "<<std::endl;
    for(unsigned int i = 0; i<globalOctreeData.numNodes; ++i)
    {
        std::cout<<i<<": "<<globalOctreeData.internalToLeaf[i]<<std::endl;
    }
    std::cout<<"leafToInternal: "<<std::endl;
    for(unsigned int i = 0; i<globalOctreeData.numNodes; ++i)
    {
        std::cout<<i<<": "<<globalOctreeData.leafToInternal[i]<<std::endl;
    }
    std::cout<<"LEVEL: "<<std::endl;
    for(unsigned int i = 0; i<globalOctreeData.numNodes; ++i)
    {
        std::cout<<i<<": "<<globalTree.level(i)<<std::endl;
    }
    std::cout<<"IS LEAF: "<<std::endl;
    for(unsigned int i = 0; i<globalOctreeData.numNodes; ++i)
    {
        std::cout<<i<<": "<<globalTree.isLeaf(i)<<std::endl;
    }


    std::cout<<"FOCUSED TREE"<<std::endl;
    auto focusedTree = domain.focusTree();
    auto focusedTreeOctree = focusedTree.octreeViewAcc();
    std::cout<<"Number of numLeafNodes: "<<focusedTreeOctree.numLeafNodes<<std::endl;
    std::cout<<"Number of numInternalNodes: "<<focusedTreeOctree.numInternalNodes<<std::endl;
    std::cout<<"Number of numNodes: "<<focusedTreeOctree.numNodes<<std::endl;

    std::cout<<"Prefixes: "<<std::endl;
    for(unsigned int i = 0; i < focusedTreeOctree.numNodes; ++i)
    {
        std::cout<<i<<": "<<focusedTreeOctree.prefixes[i]<<std::endl;
    }
    std::cout<<"childOffsets: "<<std::endl;
    for(unsigned int i = 0; i < focusedTreeOctree.numNodes; ++i)
    {
        std::cout<<i<<": "<<focusedTreeOctree.childOffsets[i]<<std::endl;
    }
    std::cout<<"parents: "<<std::endl;
    for(unsigned int i = 0; i < (focusedTreeOctree.numNodes - 1)/8; ++i)
    {
        std::cout<<i<<": "<<focusedTreeOctree.parents[i]<<std::endl;
    }
    std::cout<<"internalToLeaf: "<<std::endl;
    for(unsigned int i = 0; i<focusedTreeOctree.numNodes; ++i)
    {
        std::cout<<i<<": "<<focusedTreeOctree.internalToLeaf[i]<<std::endl;
    }
    std::cout<<"leafToInternal: "<<std::endl;
    for(unsigned int i = 0; i<focusedTreeOctree.numNodes; ++i)
    {
        std::cout<<i<<": "<<focusedTreeOctree.leafToInternal[i]<<std::endl;
    }
    std::cout<<"Number of particles per focused tree leaf cell: "<<std::endl;
    auto leafCounts = focusedTree.leafCounts();
    for(unsigned int i = 0; i < leafCounts.size(); ++i)
    {
        std::cout<<i<<": "<<leafCounts[i]<<std::endl;
    }
    std::cout<<"Centers of focused tree leaf cells: "<<std::endl;
    auto geoCentersAcc = focusedTree.geoCentersAcc();
    for(unsigned int i = 0; i < geoCentersAcc.size(); ++i)
    {
        std::cout<<i<<": "<<geoCentersAcc[i][0]<<" "<<geoCentersAcc[i][1]<<" "<<geoCentersAcc[i][2]<<std::endl;
    }
    std::cout<<"Sizes of focused tree leaf cells: "<<std::endl;
    auto geoSizesAcc = focusedTree.geoSizesAcc();
    for(unsigned int i = 0; i < geoSizesAcc.size(); ++i)
    {
        std::cout<<i<<": "<<geoSizesAcc[i][0]<<" "<<geoSizesAcc[i][1]<<" "<<geoSizesAcc[i][2]<<std::endl;
    }
    std::cout<<"Local start/end cell: "<<std::endl;
    std::cout<<domain.startCell()<<" "<<domain.endCell()<<std::endl;

    std::cout<<"Focused tree cells: "<<std::endl;
    for (unsigned int i = 0; i < geoCentersAcc.size(); ++i) {
        std::cout << geoCentersAcc[i][0] - std::abs(geoSizesAcc[i][0]) << "," << geoCentersAcc[i][0] + std::abs(geoSizesAcc[i][0]) << ","
            << geoCentersAcc[i][1] - std::abs(geoSizesAcc[i][1]) << "," << geoCentersAcc[i][1] + std::abs(geoSizesAcc[i][1]) << ","
            << geoCentersAcc[i][2] - std::abs(geoSizesAcc[i][2]) << "," << geoCentersAcc[i][2] + std::abs(geoSizesAcc[i][2]) << "\n";
    }
    std::cout << std::endl;

    // Create csv file for visualization

    std::string filename = "/capstor/scratch/cscs/bignamic/ART4SKAWorks/pkdgrav3/pkdgrav3_example_runs/gauss.csv";
    std::ofstream out(filename);

    // Save original domain box
    out << box.xmin() << "," << box.xmax() << ","
        << box.ymin() << "," << box.ymax() << ","
        << box.zmin() << "," << box.zmax() << ","
        << 0. << "\n";

    // Save rebuilt box
    box = domain.box();
    out << box.xmin() << "," << box.xmax() << ","
        << box.ymin() << "," << box.ymax() << ","
        << box.zmin() << "," << box.zmax() << ","
        << 1. << "\n";

    // Save leafs
    for (unsigned int i = 0; i < geoCentersAcc.size(); ++i) {
        out << geoCentersAcc[i][0] - std::abs(geoSizesAcc[i][0]) << "," << geoCentersAcc[i][0] + std::abs(geoSizesAcc[i][0]) << ","
            << geoCentersAcc[i][1] - std::abs(geoSizesAcc[i][1]) << "," << geoCentersAcc[i][1] + std::abs(geoSizesAcc[i][1]) << ","
            << geoCentersAcc[i][2] - std::abs(geoSizesAcc[i][2]) << "," << geoCentersAcc[i][2] + std::abs(geoSizesAcc[i][2]) << ","
            << 2. << "\n";
    }

    // Save particles
    for (unsigned int i = 0; i < x.size(); ++i) {
        out << x[i] << "," << y[i]<< "," << z[i] << ","
            << 10. << "\n"; 
        // out << x[i]*(box.xmax() - box.xmin()) + box.xmin()<< "," << y[i]*(box.ymax() - box.ymin()) + box.ymin()<< "," << z[i]*(box.zmax() - box.zmin()) + box.zmin() << ","
        //     << 10. << "\n"; 
    }
    out.close();
    return 0;
}