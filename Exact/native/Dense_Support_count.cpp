#include <fstream>
#include <iostream>
#include <random>
#include <vector>
#include <algorithm>
#include <set>
#include <map>
#include <ctime>
#include <unordered_map>
#include <unordered_set>
#include <filesystem>
#include <cassert>
#include "read_data.cpp"
#include "HelperFunc.h"
using namespace std;



void WriteAdjacentFile(const vector<vector<int>>& hyperedge_adj, const string& input_path) {
    WriteAdjacencyToFile(hyperedge_adj, input_path + "/DenseTruss/Adjacent.txt");
}


void WriteComplexDenseFile(const vector<vector<int>>& hyperedge_adj, const string& input_path) {
    WriteAdjacencyToFile(hyperedge_adj, input_path + "/DenseTruss/Complex.txt");
}

void SaveAdjacent(
    const std::string& input_path,
    const std::vector<std::vector<std::vector<int>>>& hyperedge2node2hyperedge)
{
    std::ofstream fout(input_path + "/DenseTruss/H2V2H.txt");

    if (!fout.is_open()) {
        std::cerr << "Cannot open H2V2H.txt" << std::endl;
        return;
    }

    for (size_t e = 0; e < hyperedge2node2hyperedge.size(); e++) {

        for (size_t v = 0; v < hyperedge2node2hyperedge[e].size(); v++) {

            if (v > 0)
                fout << " | ";

            for (size_t i = 0; i < hyperedge2node2hyperedge[e][v].size(); i++) {

                if (i > 0)
                    fout << ' ';

                fout << hyperedge2node2hyperedge[e][v][i];
            }
        }

        fout << '\n';
    }

    fout.close();
}



#include <fstream>
#include <sstream>
#include <string>
#include <vector>

bool LoadAdjacent(
    const std::string& input_path,
    std::vector<std::vector<std::vector<int>>>& hyperedge2node2hyperedge)
{
    std::ifstream fin(input_path + "/DenseTruss/H2V2H.txt");

    if (!fin.is_open())
        return false;

    hyperedge2node2hyperedge.clear();

    std::string line;

    while (std::getline(fin, line))
    {
        std::vector<std::vector<int>> hyperedge;

        std::stringstream ss(line);
        std::string part;

        while (std::getline(ss, part, '|'))
        {
            std::stringstream nums(part);

            std::vector<int> vertex;
            int x;

            while (nums >> x)
                vertex.push_back(x);

            hyperedge.push_back(std::move(vertex));
        }

        hyperedge2node2hyperedge.push_back(std::move(hyperedge));
    }

    return true;
}


int main(int argc, char *argv[])
{

	if (argc != 2)
    {
        cerr << "Usage: support-count.exe <input_path>" << endl;
        return 1;
    }

    string input_path = argv[1];

	clock_t start;
	clock_t run_start;
	int progress;

	string graphFile = input_path+"Hypergraph.txt";

    cout << "Reading hypergraph from: " << graphFile << endl;

	// Read data
	start = clock();
	vector< vector<int> > node2hyperedge;
	vector< vector<int> > hyperedge2node;
	vector< unordered_set<int> > hyperedge2node_set;
    vector< unordered_set<int> > node2hyperedge_set;
	read_data(graphFile, node2hyperedge, hyperedge2node, hyperedge2node_set);

	


	int V = node2hyperedge.size(), E = hyperedge2node.size();




	// Make adjacency list
	start = clock(); run_start = clock();
	hyperedge2node.resize(E); hyperedge2node_set.resize(E);
	vector<vector<int>> hyperedge_adj;

	hyperedge_adj.resize(E);
	vector<long long> upd_time(E, -1LL);


    // new structure, only for this version

	

    vector<unordered_map<int, uint32_t>> hyperedge_bitmap(E);


    


	for (int hyperedge_a = 0; hyperedge_a < E; hyperedge_a++){
		long long l_hyperedge_a = (long long)hyperedge_a;
		for (int i=0; i<hyperedge2node[hyperedge_a].size(); i++){
            int node=hyperedge2node[hyperedge_a][i];
			for (int j=0; j<node2hyperedge[node].size(); j++){
                int hyperedge_b=node2hyperedge[node][j];
				if (hyperedge_b == hyperedge_a) continue;
				if ((upd_time[hyperedge_b] >> 31) ^ hyperedge_a){
					hyperedge_adj[hyperedge_b].push_back(hyperedge_a);
                }
			}
		}
	}

   
    
	


	
	removeDuplicatesFromHyperedgeAdj(hyperedge_adj);


    WriteAdjacentFile(hyperedge_adj, input_path);
    



    // hyperedge to vertex to another hyperedge index build
    vector<vector<vector<int>>> hyperedge2node2hyperedge(E);
    std::ifstream fin(input_path + "/DenseTruss/H2V2H.txt");

    if (fin)
    {
        // 文件存在
        LoadAdjacent(input_path, hyperedge2node2hyperedge);
    }
    else
    {
        // 文件不存在
        vector<int> index_ref(E,-1);
        


        for(int i=0; i<E; i++){
            int hyperedge_1=i;
            hyperedge2node2hyperedge[hyperedge_1].resize(hyperedge2node[hyperedge_1].size());
            for(int j=0; j<hyperedge_adj[hyperedge_1].size(); j++){
                int hyperedge_2=hyperedge_adj[hyperedge_1][j];
                index_ref[hyperedge_2]=j;
            }  

            for(int j=0; j<hyperedge2node[hyperedge_1].size(); j++){
                int node=hyperedge2node[hyperedge_1][j];
                hyperedge2node2hyperedge[hyperedge_1][j].resize(node2hyperedge[node].size(),-1);
                for(int k=0; k<node2hyperedge[node].size(); k++){
                    int hyperedge_2=node2hyperedge[node][k];
                    if(hyperedge_2==hyperedge_1) continue;
                    hyperedge2node2hyperedge[hyperedge_1][j][k]=index_ref[hyperedge_2];
                }
            }
        }
        SaveAdjacent(input_path, hyperedge2node2hyperedge);
    }

    

    // support number counting and build  blooms structure

    start = clock(); run_start = clock();
	vector<int> hyperedge_sup(hyperedge_adj.size(), 0);
    vector<vector<int>> hyperedge_denseNum(E);
    for(int i=0; i<E; i++) hyperedge_denseNum[i].resize(hyperedge_adj[i].size(),0);



	vector<int> hyperedge_signal_firstlevel(E, -1);
	vector<int> hyperedge_signal_secondlevel(E, -1);






    vector<int> Count_Num(E,0);
    for(int i=0; i<hyperedge_adj.size();i++){
        int hyperedge_1=i;


        for(int index_12=0; index_12<hyperedge_adj[hyperedge_1].size(); index_12++){
            int hyperedge_2=hyperedge_adj[hyperedge_1][index_12];
            if(hyperedge_2<=hyperedge_1) continue;

            int p= 0, t = 0;
            int node_to_h1=-1; int node_to_h2=-1;
            while(p<hyperedge2node[hyperedge_1].size() && t<hyperedge2node[hyperedge_2].size()){
                int node_1=hyperedge2node[hyperedge_1][p];
                int node_2=hyperedge2node[hyperedge_2][t];

                if(node_1==node_2){
                    for(int node_to_h3=0; node_to_h3<node2hyperedge[node_1].size(); node_to_h3++){
                        int hyperedge_3=node2hyperedge[node_1][node_to_h3];
                        if(hyperedge_3<=hyperedge_2) {
                            if(hyperedge_3==hyperedge_1){
                                node_to_h1=node_to_h3;
                            }else if(hyperedge_3==hyperedge_2){
                                node_to_h2=node_to_h3;
                            }
                            continue;
                        }


                        if(hyperedge_signal_firstlevel[hyperedge_3]==hyperedge_1 && hyperedge_signal_secondlevel[hyperedge_3]==hyperedge_2){
                            if(Count_Num[hyperedge_3]>=0){
                                Count_Num[hyperedge_3]+=1;
                                int index_13=hyperedge2node2hyperedge[hyperedge_1][p][node_to_h3];
                                int index_23=hyperedge2node2hyperedge[hyperedge_2][t][node_to_h3];
                                hyperedge_denseNum[hyperedge_1][index_13]+=1;
                                hyperedge_denseNum[hyperedge_1][index_12]+=1;
                                hyperedge_denseNum[hyperedge_2][index_23]+=1;
                            }
                            continue;
                        }
                        hyperedge_signal_firstlevel[hyperedge_3]=hyperedge_1;
                        hyperedge_signal_secondlevel[hyperedge_3]=hyperedge_2;
                        hyperedge_sup[hyperedge_1]+=1;
                        hyperedge_sup[hyperedge_2]+=1;
                        hyperedge_sup[hyperedge_3]+=1;
                        Count_Num[hyperedge_3]=0;



                    }
                    ++p;
                    ++t;
                }else if(node_1<node_2){
                    ++p;
                }else{
                    ++t;
                }
            }


        }

    }


    vector<int> hyperedge_current_index(E,0);

    for(int hyperedge_1=0; hyperedge_1<hyperedge_adj.size(); hyperedge_1++){
        for(int index_12=0; index_12<hyperedge_adj[hyperedge_1].size(); index_12++){
            int hyperedge_2 = hyperedge_adj[hyperedge_1][index_12];
            if(hyperedge_2<=hyperedge_1) continue;
            int index_21 = hyperedge_current_index[hyperedge_2];


            

            assert(hyperedge_adj[hyperedge_2][index_21] == hyperedge_1);

            hyperedge_denseNum[hyperedge_2][index_21] = hyperedge_denseNum[hyperedge_1][index_12];
            

            hyperedge_current_index[hyperedge_2] += 1;

        }
    }


    WriteComplexDenseFile(hyperedge_denseNum, input_path);

    
    /*
	for(int i=0; i<hyperedge_adj.size();i++){

		const vector<int>& neighbors = hyperedge_adj[i];
		int hyperedge_1=i;

        for (int a = Index_signal[hyperedge_1]; a < neighbors.size(); ++a) {
            int hyperedge_2 = neighbors[a];

            Triangle_count[hyperedge_2]=a;
            const vector<int>& nodes_2 = hyperedge2node[hyperedge_2];

			int p = 0, t = 0;
			SingleEdge_bitmap[hyperedge_2] = 0;
			SingleEdge_bitmap_reverse[hyperedge_2] = 0;
            Same_Num[hyperedge_2] = 0;
			while (p < hyperedge2node[hyperedge_2].size() && t < hyperedge2node[hyperedge_1].size()) {
				int node_3 = hyperedge2node[hyperedge_2][p];
				int node_4 = hyperedge2node[hyperedge_1][t];

				if (node_3 == node_4) {
					SingleEdge_bitmap[hyperedge_2] |= (1U << p);
					SingleEdge_bitmap_reverse[hyperedge_2] |= (1U << t);
                    Same_Num[hyperedge_2]+=1;
					++p; ++t;
				} else if (node_3 < node_4) {

					int cur_node = node_3;
					if (node_signal[cur_node] != hyperedge_1) {
						node_signal[cur_node] = hyperedge_1;
						node_position[cur_node] = 0;
						node_connection[cur_node].clear();
						node_connection[cur_node].push_back(hyperedge_2);
					} else {
						node_connection[cur_node].push_back(hyperedge_2);
					}
					++p;
				} else {

					++t;
				}
			}


			while (p < hyperedge2node[hyperedge_2].size()) {
				int cur_node = hyperedge2node[hyperedge_2][p];
				if (node_signal[cur_node] != hyperedge_1) {
					node_signal[cur_node] = hyperedge_1;
					node_position[cur_node] = 0;
					node_connection[cur_node].clear();
					node_connection[cur_node].push_back(hyperedge_2);
				} else {
					node_connection[cur_node].push_back(hyperedge_2);
				}
				++p;
			}
        }

		


		for (int a = Index_signal[hyperedge_1]; a < neighbors.size(); ++a) {
			int hyperedge_2 = neighbors[a];


			const vector<int>& nodes_2 = hyperedge2node[hyperedge_2];
			for (size_t p = 0; p < hyperedge2node[hyperedge_2].size(); ++p) {

				if (!((SingleEdge_bitmap[hyperedge_2] >> p) & 1)) {
					int cur_node=hyperedge2node[hyperedge_2][p];
					node_position[cur_node]+=1;
					int loc=node_position[cur_node];
					while(loc<node_connection[cur_node].size()){
						int hyperedge_3=node_connection[cur_node][loc];
                        
						if(hyperedge_signal_firstlevel[hyperedge_3]!=hyperedge_1){
							hyperedge_signal_firstlevel[hyperedge_3]=hyperedge_1;
							hyperedge_signal_secondlevel[hyperedge_3]=hyperedge_2;
							hyperedge_signal_secondlevel[hyperedge_3]=hyperedge_2;			
							int common = SingleEdge_bitmap_reverse[hyperedge_2] & SingleEdge_bitmap_reverse[hyperedge_3];
							
							if(common==0){
								hyperedge_sup[hyperedge_1]+=1;
								hyperedge_sup[hyperedge_2]+=1;
								hyperedge_sup[hyperedge_3]+=1;
                                sparsenum+=1;

							}else{
                                repeat_count_num+=1;
                            }
						}else{
							if(hyperedge_signal_secondlevel[hyperedge_3]==hyperedge_2){
								loc+=1;
								continue;
							}else{
								hyperedge_signal_secondlevel[hyperedge_3]=hyperedge_2;									
								int common = SingleEdge_bitmap_reverse[hyperedge_2] & SingleEdge_bitmap_reverse[hyperedge_3];

                                
								if(common==0){			
									hyperedge_sup[hyperedge_1]+=1;
									hyperedge_sup[hyperedge_2]+=1;
									hyperedge_sup[hyperedge_3]+=1;
                                    sparsenum+=1;
									
								}else{
                                    repeat_count_num+=1;
                                }
							}
						}
						loc+=1;
					}
				}else{
                    
					int cur_node=hyperedge2node[hyperedge_2][p];
					for(int l=0; l<node2hyperedge[cur_node].size(); l++){
						int hyperedge_3=node2hyperedge[cur_node][l];
                        if(hyperedge_3<=hyperedge_2) continue;
						if(signal_firstlevel[hyperedge_3]==hyperedge_1 && signal_secondlevel[hyperedge_3]==hyperedge_2){
                            if(repeat_Num[hyperedge_3]==-1){
                                repeat_Num[hyperedge_3]=1;
                                hyperedge_pair_complex[hyperedge_1][hyperedge_2]+=1;
                                hyperedge_pair_complex[hyperedge_1][hyperedge_3]+=1;
                                hyperedge_pair_complex[hyperedge_2][hyperedge_3]+=1;
                            }
                            continue;
                        }


                        repeat_Num[hyperedge_3]=-1;
                        
						signal_firstlevel[hyperedge_3]=hyperedge_1;
						signal_secondlevel[hyperedge_3]=hyperedge_2;
						
						hyperedge_sup[hyperedge_1]+=1;
						hyperedge_sup[hyperedge_2]+=1;
						hyperedge_sup[hyperedge_3]+=1;

                        densenum+=1;

						Edge_node_Edge_count[hyperedge_2][p][l]+=1;

					}

				}
			}

		}

	}
    */

	ofstream fout2(input_path + "/DenseTruss/Dense_Support.txt");
	for (int i = 0; i < hyperedge_sup.size(); ++i) {
		fout2 << i << " " << hyperedge_sup[i] << "\n";
	}
	fout2.close();

    cout << "The support computation done " <<   endl;


	return 0;
}
