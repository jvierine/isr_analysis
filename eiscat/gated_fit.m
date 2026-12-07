function gated_fit(radar, data_dir, output_dir, start_utc, stop_utc, integration_seconds)
% Run a GUISDAP fit on the experiment's native range gates.
arguments
    radar (1,:) char {mustBeMember(radar, {'vhf','uhf'})}
    data_dir (1,:) char
    output_dir (1,:) char
    start_utc (1,6) double
    stop_utc (1,6) double
    integration_seconds (1,1) double {mustBePositive,mustBeFinite}
end
assert(datenum(stop_utc) > datenum(start_utc), 'Invalid UTC interval');
assert(isfolder(data_dir), 'Missing input directory');
assert(~isfolder(output_dir), 'Use a new output directory for each fit');
mkdir(output_dir);
if strcmp(radar,'vhf')
    name_expr = 'bella';
    siteid = 4;
    expver = 1;
else
    name_expr = 'beata';
    siteid = 3;
    expver = 2;
end
setup_file = fullfile(output_dir,'setup.m');
file = fopen(setup_file,'w');
assert(file > 0, 'Cannot write GUISDAP setup');
cleanup = onCleanup(@() fclose(file));
quote = @(s) strrep(s,'''','''''');
fprintf(file, 'name_expr=''%s''; siteid=%d; expver=%d;\n', name_expr,siteid,expver);
fprintf(file, 'data_path=''%s''; result_path=''%s'';\n',quote(data_dir),quote(output_dir));
fprintf(file, 't1=%s; t2=%s; intper=%.9g;\n',mat2str(start_utc),mat2str(stop_utc),integration_seconds);
fprintf(file, 'rt=0; figs=[0 0 0 0 0]; extra=''analysis_HDF=1;'';\n');
clear cleanup
run_setup(setup_file);
products = dir(fullfile(output_dir,'**','*.hdf5'));
assert(any([products.bytes]>0), 'GUISDAP produced no HDF5 result');
end

function run_setup(setup_file)
gupclean = 1; %#ok<NASGU>
start_GUP
global a_gfd path_exps
run(setup_file);
a_gfd = struct('name_expr',name_expr,'siteid',siteid,'expver',expver, ...
    'data_path',data_path,'result_path',result_path,'t1',t1,'t2',t2, ...
    'intper',intper,'rt',rt,'figs',figs,'extra',extra,'path_exps',path_exps);
go_on();
end
